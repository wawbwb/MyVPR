"""Compare cross-view and same-view regularized canonical correlation readouts."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_complement_prediction as prior

m,s=prior.m,prior.s
OUT=Path('logs/chapter3_c_cross_view_correlations_v1')


def inverse_root(x):
    cov=x.T@x/len(x)
    values, axes=torch.linalg.eigh(cov)
    penalty=cov.diag().mean()
    return (axes*(values.clamp_min(0)+penalty).rsqrt())@axes.T


def fit(x,y):
    xm,ym=x.mean(0),y.mean(0)
    u,v=x-xm,y-ym
    ux,vx=inverse_root(u),inverse_root(v)
    left,_,right=torch.linalg.svd((u@ux).T@(v@vx)/len(x),full_matrices=False)
    return xm,ym,ux@left[:,:128],vx@right[:128].T


def encode(x,y,params):
    xm,ym,left,right=params
    a=F.normalize((x-xm)@left)
    b=F.normalize((y-ym)@right)
    return torch.cat((a,b),dim=1)*(.5**.5)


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
    pools=torch.load(prior.probe.OUT/'post_b.pt',weights_only=True)
    order=np.random.default_rng(813).permutation(len(data['places']))
    train,held=[(p[:,None]*4+np.arange(4)).ravel() for p in (order[:470],order[470:])]
    x,y=data['target'].cuda(),F.normalize(F.normalize(pools.cuda(),dim=1).mean((2,3)))
    # All paired controls see the same marginal data.
    _,_,axes=torch.pca_lowrank(x[train],q=256,center=True,niter=4)
    x=x@axes
    xt,yt=x[train],y[train]
    group=yt.reshape(-1,4,yt.shape[-1])
    cross=torch.cat([group.roll(shift,dims=1).flatten(0,1) for shift in (1,2,3)])
    params={'cross':fit(xt.repeat(3,1),cross),'same':fit(xt,yt),'wrong':fit(xt,yt.roll(4*211,0))}
    yy=y[held]
    positive=yy.reshape(-1,4,yy.shape[-1]).roll(1,dims=1).flatten(0,1)
    report={'held_cross_view_cosine':{}}
    for k,(xm,ym,left,right) in params.items():
        u=F.normalize((x[held]-xm)@left)
        v=F.normalize((positive-ym)@right)
        report['held_cross_view_cosine'][k]={'positive':(u*v).sum(1).mean().item(),
                                           'wrong':(u*v.roll(149*4,0)).sum(1).mean().item()}
    s.readout.atomic_save(OUT/'weights.pt',dict(axes=axes.cpu(),params={k:[t.cpu() for t in v] for k,v in params.items()}))
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
        pool=torch.load(prior.public.OUT/f'{tag}_pool.pt',weights_only=True).cuda()
        regional=F.normalize(pool.mean(2))
        del pool
        reduced=torch.cat([torch.from_numpy(base[i:i+256]).cuda()@axes for i in range(0,len(base),256)])
        banks={'base':None,'raw':regional}
        banks.update({k:encode(reduced,regional,v) for k,v in params.items()})
        hits=prior.search(base,q,g,truth,banks)
        with np.load(prior.public.OUT/f'{tag}_hits.npz') as old:
            np.testing.assert_array_equal(hits['base'],old['base'])
            np.testing.assert_array_equal(hits['raw'],old['mean'])
        b=hits['base']
        report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                            lost=(b&~v).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,report,flush=True)


if __name__=='__main__':
    torch.manual_seed(813)
    main()
