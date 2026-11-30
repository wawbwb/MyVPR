"""Fixed symmetric-descriptor interpolation with an equal-angle reverse control."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_query_assignment_symmetric as previous

s=previous.s
OUT=Path('logs/chapter3_c_bounded_query_assignment_v1')
WEIGHTS={'base':0.,'eighth':.125,'quarter':.25,'half':.5,'symmetric':1.,'reverse_quarter':.25}


def combine(base,end,name):
    if name=='base':
        return base
    if name=='symmetric':
        return end
    v=F.normalize(base+(end-base)*WEIGHTS[name],dim=1)
    if name=='reverse_quarter':
        unit=F.normalize(base,dim=1)
        v=2*(v*unit).sum(1,keepdim=True)*unit-v
    return v


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>1700*1024**2
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    s.verify(previous.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(previous.OUT/'completed.json'),
                      weights=WEIGHTS,primary='quarter'),True)
    reports={}
    for ds in previous.graph.shared.retrieval.benchmark_datasets(322):
        tag=ds.dataset_name+'_322'
        base=torch.empty(len(ds),12288)
        end=torch.empty_like(base)
        offset=0
        for p in sorted((previous.OUT/tag).glob('batch_*.pt')):
            item=torch.load(p,mmap=True,weights_only=True)
            ids=item['ids']
            assert torch.equal(ids,torch.arange(offset,offset+len(ids)))
            base[ids]=item['desc']['base']
            end[ids]=item['desc']['symmetric']
            offset+=len(ids)
        assert offset==len(ds)
        hits={}
        displacements={}
        for name in WEIGHTS:
            start=ds.num_references
            queries=torch.cat([combine(a.cuda(),b.cuda(),name) for a,b in zip(base[start:].split(128),end[start:].split(128))])
            displacements[name]=float(torch.cat([(chunk-base[start+j:start+j+len(chunk)].cuda()).norm(dim=1)
                         for j,chunk in zip(range(0,len(queries),128),queries.split(128))]).median())
            best=queries.new_empty(len(queries),0)
            indices=torch.empty(len(queries),0,dtype=torch.long,device='cuda')
            for j in range(0,start,512):
                stop=min(j+512,start)
                refs=combine(base[j:stop].cuda(),end[j:stop].cuda(),name)
                scores,idx=(queries@refs.T).topk(min(10,len(refs)))
                best,order=torch.cat((best,scores),1).topk(10)
                indices=torch.cat((indices,idx+j),1).gather(1,order)
            hits[name]=np.asarray([[np.isin(row[:k],gt).any() for k in (1,10)] for row,gt in zip(indices.cpu().numpy(),ds.ground_truth)])
            del queries
        with np.load(previous.OUT/f'{tag}_hits.npz') as saved:
            for name in ('base','symmetric'):
                np.testing.assert_array_equal(hits[name],saved[name])
        rows={name:dict(correct=h.sum(0).tolist(),fixed=(h&~hits['base']).sum(0).tolist(),lost=(~h&hits['base']).sum(0).tolist(),
                        retained_endpoint_fixes=(h&hits['symmetric']&~hits['base']).sum(0).tolist()) for name,h in hits.items()}
        reports[tag]=dict(queries=len(ds.ground_truth),hits=rows,median_query_l2=displacements)
        print(tag,reports[tag],flush=True)
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
    s.write(OUT/'summary.json',reports)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
