"""Replicate same-view CCA and test each projected branch on its own."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_cross_view_correlations as cca

prior,m,s=cca.prior,cca.m,cca.s
OUT=Path('logs/chapter3_c_same_view_replication_v1')


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(m.OUT/'train.pt',weights_only=True)
    pool=torch.load(prior.probe.OUT/'post_b.pt',weights_only=True).cuda()
    x=data['target'].cuda()
    y=F.normalize(F.normalize(pool,dim=1).mean((2,3)))
    fitted={}
    for seed in m.SEEDS:
        torch.manual_seed(seed)
        places=np.random.default_rng(seed).choice(len(data['places']),470,replace=False)
        rows=(places[:,None]*4+np.arange(4)).ravel()
        _,_,axes=torch.pca_lowrank(x[rows],q=256,center=True,niter=4)
        fitted[str(seed)]=(axes,cca.fit(x[rows]@axes,y[rows]))
    old=torch.load(cca.OUT/'weights.pt',weights_only=True)
    fitted['original']=(old['axes'].cuda(),[v.cuda() for v in old['params']['same']])
    del pool,x,y
    torch.cuda.empty_cache()
    report={}
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
        pool=torch.load(prior.public.OUT/f'{tag}_pool.pt',weights_only=True).cuda()
        y=F.normalize(pool.mean(2))
        del pool
        banks={'base':None,'raw':y}
        for seed,(axes,(xm,ym,left,right)) in fitted.items():
            z=torch.cat([torch.from_numpy(base[i:i+256]).cuda()@axes for i in range(0,len(base),256)])
            a=F.normalize((z-xm)@left)
            b=F.normalize((y-ym)@right)
            banks[f'joint_{seed}']=torch.cat((a,b),dim=1)*(.5**.5)
            if seed!='original':
                banks[f'global_{seed}']=a
                banks[f'regional_{seed}']=b
                banks[f'pca_{seed}']=F.normalize((z-xm)[:,:128])
        result=prior.search(base,q,g,truth,banks)
        del banks
        with np.load(cca.OUT/f'{tag}_hits.npz') as archived:
            np.testing.assert_array_equal(result['base'],archived['base'])
            np.testing.assert_array_equal(result['joint_original'],archived['same'])
        baseline=result['base']
        report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                            lost=(baseline&~v).sum(0).tolist()) for k,v in result.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**result)
        s.write(OUT/'summary.json',report)
        print(tag,{k:v['correct'] for k,v in report[tag].items()},flush=True)


if __name__=='__main__':
    main()
