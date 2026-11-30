"""Audit score interpolation for the already trained sorting-protection router."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_adaptive_impostors_public as public

s=public.s
WEIGHTS=(.25,.5,.75)
OUT=Path('logs/chapter3_c_online_rank_protection_score_guard_v1')


def evaluate(base,changed,q,g,truth,weights):
    original=torch.from_numpy(base[g]).cuda()
    corrected=torch.from_numpy(changed[g]).cuda()
    max_refs=max(map(len,truth))
    labels=np.full((len(q),max_refs),-1,dtype=np.int64)
    for row,ids in zip(labels,truth):
        row[:len(ids)]=ids
    labels=torch.from_numpy(labels).cuda()
    all_hits={w:[] for w in weights}
    for start in range(0,len(q),48):
        ix=q[start:start+48]
        before=torch.from_numpy(base[ix]).cuda()@original.T
        after=torch.from_numpy(changed[ix]).cuda()@corrected.T
        gt=labels[start:start+len(ix)]
        for w in weights:
            top=((1-w)*before+w*after).topk(10).indices
            correct=(top[:,:,None]==gt[:,None,:]).any(2)
            all_hits[w].append(torch.stack((correct[:,0],correct.any(1)),dim=1))
    return {w:torch.cat(rows).cpu().numpy() for w,rows in all_hits.items()}


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>4200*1024**2
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    test=sys.argv[1:]==['--pitts-test']
    out=OUT.with_name(OUT.name.replace('_v1','_test_v1')) if test else OUT
    out.mkdir(exist_ok=True)
    report={}
    for msls in ((False,) if test else (True,False)):
        suffix='test' if test else 'msls' if msls else 'public'
        source=Path(f'logs/chapter3_c_online_rank_protection_{suffix}_v1')
        for _,tag,base,q,g,truth,archived,_,_,_ in public.benchmark(test,msls):
            with np.load(source/'hits.npz') as old:
                np.testing.assert_array_equal(archived,old['base'])
                hits={k:old[k] for k in old.files if k.startswith(('online_','frozen_')) or k=='base'}
                rank2=old['baseline_rank2']
            for name in tuple(hits):
                if name=='base':
                    continue
                if test and not name.startswith('online_'):
                    continue
                changed=np.load(source/f'{name}.npy',mmap_mode='r')
                for w,value in evaluate(base,changed,q,g,truth,(.25,) if test else WEIGHTS).items():
                    hits[f'{name}_{w}']=value
                del changed
            b=hits['base']
            report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                                lost=(b&~v).sum(0).tolist(),rank2_fixed=int((v[:,0]&rank2).sum()))
                         for k,v in hits.items()}
            np.savez_compressed(out/f'{tag}.npz',**hits,rank2=rank2)
            s.write(out/'summary.json',report)
            print(tag,{k:v['correct'] for k,v in report[tag].items()},flush=True)


if __name__=='__main__':
    main()
