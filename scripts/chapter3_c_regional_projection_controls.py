"""Compare matched regional CCA, displaced pairs and regional PCA."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_same_view_replication as replication

cca,prior,m,s=replication.cca,replication.prior,replication.m,replication.s
OUT=Path('logs/chapter3_c_regional_projection_controls_v1')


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
    pools=torch.load(prior.probe.OUT/'post_b.pt',weights_only=True).cuda()
    x=data['target'].cuda()
    y=F.normalize(F.normalize(pools,dim=1).mean((2,3)))
    models={}
    for seed in m.SEEDS:
        torch.manual_seed(seed)
        places=np.random.default_rng(seed).choice(len(data['places']),470,replace=False)
        rows=(places[:,None]*4+np.arange(4)).ravel()
        _,_,axes=torch.pca_lowrank(x[rows],q=256,center=True,niter=4)
        tx,ty=x[rows]@axes,y[rows]
        _,mean,_,right=cca.fit(tx,ty)
        models[f'cca_{seed}']=(mean,right)
        _,wrong_mean,_,wrong_right=cca.fit(tx,ty.roll(211*4,0))
        models[f'wrong_{seed}']=(wrong_mean,wrong_right)
        center=ty.mean(0)
        _,vectors=torch.linalg.eigh((ty-center).T@(ty-center))
        models[f'pca_{seed}']=(center,vectors[:,-128:])
    s.readout.atomic_save(OUT/'weights.pt',{k:[t.cpu() for t in v] for k,v in models.items()})
    del x,y,pools
    torch.cuda.empty_cache()
    report={}
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
        pool=torch.load(prior.public.OUT/f'{tag}_pool.pt',weights_only=True).cuda()
        regional=F.normalize(pool.mean(2))
        del pool
        banks={'base':None,'raw':regional}
        banks.update({k:F.normalize((regional-mean)@weight) for k,(mean,weight) in models.items()})
        hits=prior.search(base,q,g,truth,banks)
        del banks
        with np.load(replication.OUT/f'{tag}_hits.npz') as old:
            np.testing.assert_array_equal(hits['base'],old['base'])
            for seed in m.SEEDS:
                np.testing.assert_array_equal(hits[f'cca_{seed}'],old[f'regional_{seed}'])
        b=hits['base']
        report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                            lost=(b&~v).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,{k:v['correct'] for k,v in report[tag].items()},flush=True)


if __name__=='__main__':
    main()
