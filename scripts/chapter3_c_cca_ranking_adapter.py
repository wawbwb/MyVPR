"""Adapt frozen regional CCA using the ordering under full A+B fusion."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_regional_projection_controls as controls

s,m,prior=controls.s,controls.m,controls.prior
OUT=Path('logs/chapter3_c_cca_ranking_adapter_v1')


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual=nn.Sequential(nn.Linear(128,32,bias=False),nn.GELU(),nn.Linear(32,128,bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self,x):
        r=self.residual(x)
        r=r-x*(x*r).sum(1,keepdim=True)
        return F.normalize(x+r/(r.norm(dim=1,keepdim=True)/.25).clamp_min(1))


def train(z,base,seed,protect):
    torch.manual_seed(seed)
    model=Adapter().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    ids=torch.arange(len(z),device=z.device)
    ab=base@base.T
    same=ids[:,None]//4==ids[None,:]//4
    neg=ab.masked_fill(same,-torch.inf).topk(4).indices
    positives=ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device=z.device))%4
    q=ids[:,None,None].expand(-1,3,4).flatten()
    p=positives[:,:,None].expand(-1,-1,4).flatten()
    n=neg[:,None,:].expand(-1,3,-1).flatten()
    base_margin=.95*(ab[q,p]-ab[q,n])
    old=base_margin+.05*(z[q]*(z[p]-z[n])).sum(1)
    probability=(-base_margin.abs()/.035).softmax(0)
    for _ in range(384):
        take=torch.multinomial(probability,128,replacement=True)
        rows=torch.cat((q[take],p[take],n[take]))
        output=model(z[rows])
        a,b,c=output.chunk(3)
        new=base_margin[take]+.05*(a*(b-c)).sum(1)
        loss=F.softplus(-new/.02).mean()+.15*(output-z[rows]).square().sum(1).mean()
        if protect:
            guard=old[take].clamp(min=0,max=.02)
            loss=loss+25*(F.relu(guard-new)*(old[take]>0)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    weights=torch.load(controls.OUT/'weights.pt',weights_only=True,map_location='cpu')
    data=torch.load(m.OUT/'train.pt',weights_only=True)
    pooled=torch.load(prior.probe.OUT/'post_b.pt',weights_only=True).cuda()
    regional=F.normalize(F.normalize(pooled,dim=1).mean((2,3)))
    base=data['target'].cuda()
    heads={}
    for seed in m.SEEDS:
        places=np.random.default_rng(seed).choice(len(data['places']),470,replace=False)
        rows=(places[:,None]*4+np.arange(4)).ravel()
        mean,projection=weights[f'cca_{seed}']
        z=F.normalize((regional[rows]-mean.cuda())@projection.cuda())
        with torch.enable_grad():
            for arm,protect in [('rank',False),('protected',True)]:
                heads[f'{arm}_{seed}']=train(z,base[rows],seed,protect)
    s.readout.atomic_save(OUT/'weights.pt',{k:v.state_dict() for k,v in heads.items()})
    del pooled,regional,base
    torch.cuda.empty_cache()
    report={}
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
        pool=torch.load(prior.public.OUT/f'{tag}_pool.pt',weights_only=True).cuda()
        regional=F.normalize(pool.mean(2))
        del pool
        banks={'base':None}
        for seed in m.SEEDS:
            mean,projection=weights[f'cca_{seed}']
            z=F.normalize((regional-mean.cuda())@projection.cuda())
            banks[f'cca_{seed}']=z
            for arm in ('rank','protected'):
                key=f'{arm}_{seed}'
                banks[key]=heads[key](z)
        observed=prior.search(base,q,g,truth,banks)
        with np.load(controls.OUT/f'{tag}_hits.npz') as old:
            for key,v in observed.items():
                if key in old:
                    np.testing.assert_array_equal(v,old[key])
            for seed in m.SEEDS:
                observed[f'pca_{seed}']=old[f'pca_{seed}']
        b=observed['base']
        report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                            lost=(b&~v).sum(0).tolist()) for k,v in observed.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**observed)
        s.write(OUT/'summary.json',report)
        print(tag,{k:v['correct'] for k,v in report[tag].items()},flush=True)


if __name__=='__main__':
    main()
