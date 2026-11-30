"""Exact all-gallery scoring for limited two-by-two regional translations."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_regional_residual_descriptor as prior

s = prior.s
OUT = Path('logs/chapter3_c_region_shift_match_v1')


def translated(flat,query,refs,a,b):
    # A one-cell translation has two overlapping quadrants. Average over
    # these two instead of four; individual cached region norms equal 1/2.
    def partial(i,j):
        return 2*(query[:,i].flatten(1) @ refs[:,j].flatten(1).T)
    return torch.maximum(flat,torch.maximum(partial(a,b),partial(b,a)))


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2300*1024**2
    torch.cuda.set_per_process_memory_fraction(.085)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    s.verify(prior.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(prior.OUT/'completed.json'),
                      alpha=prior.WEIGHT,primary='horizontal'),True)
    reports={}
    for tag,values,q,g,truth,archived,_ in prior.graph.public_banks():
        tensors=[]
        offset=0
        for f in sorted((prior.OUT/tag).glob('batch_*.pt')):
            item=torch.load(f,weights_only=True)
            ids=item['ids']
            assert torch.equal(ids,torch.arange(offset,offset+len(ids)))
            offset+=len(ids)
            tensors.append(item['desc']['quadrants'])
        assert offset==len(values)
        sides=torch.cat(tensors).reshape(len(values),4,-1).cuda()
        refs=sides[g]
        db=torch.from_numpy(values[g]).cuda()
        arms=('base','fixed','horizontal','vertical','scrambled')
        hits={k:[] for k in arms}
        beats={k:[] for k in arms}
        for j in range(0,len(q),32):
            ix=q[j:j+32]
            base=torch.from_numpy(values[ix]).cuda()@db.T
            parts=sides[ix]
            flat=parts.flatten(1)@refs.flatten(1).T
            regional=dict(fixed=flat,
                horizontal=translated(flat,parts,refs,[0,2],[1,3]),
                vertical=translated(flat,parts,refs,[0,1],[2,3]),
                scrambled=translated(flat,parts,refs,[0,2],[3,1]))
            positives=torch.zeros_like(base,dtype=torch.bool)
            for k,gt in enumerate(truth[j:j+len(ix)]):
                positives[k,np.asarray(gt,dtype=np.int64)]=True
            rival=base.masked_fill(positives,-torch.inf).argmax(1,keepdim=True)
            for name in arms:
                score=base if name=='base' else (1-prior.WEIGHT)*base+prior.WEIGHT*regional[name]
                top=positives.gather(1,score.topk(10).indices)
                hits[name].extend(torch.stack((top[:,0],top.any(1)),1).cpu().tolist())
                beats[name].extend((score.masked_fill(~positives,-torch.inf).amax(1)>score.gather(1,rival)[:,0]).cpu().tolist())
        hits={k:np.array(v) for k,v in hits.items()}
        assert hits['base'][:,0].tolist()==archived
        with np.load(prior.OUT/f'{tag}_hits.npz') as old:
            np.testing.assert_array_equal(old['quadrants'],hits['fixed'])
            np.testing.assert_array_equal(old['base'],hits['base'])
        report={}
        for name,h in hits.items():
            base=hits['base']
            report[name]=dict(correct=h.sum(0).tolist(),fixed=(h&~base).sum(0).tolist(),lost=(~h&base).sum(0).tolist(),
                beat_original_rival_on_errors=int((np.asarray(beats[name])&~base[:,0]).sum()),
                horizontal_over=(hits['horizontal']&~h).sum(0).tolist(),horizontal_under=(h&~hits['horizontal']).sum(0).tolist())
        reports[tag]=report
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits,**{k+'_beat':v for k,v in beats.items()})
        print(tag,report,flush=True)
        del db,sides,refs
    s.write(OUT/'summary.json',reports)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
