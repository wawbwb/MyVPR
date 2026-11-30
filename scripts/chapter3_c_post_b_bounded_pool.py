"""Constrain the learned readout to small regional changes around equal pooling."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_post_b_readout_probe as p


class Pool(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.gate=nn.Sequential(nn.Conv2d(channels,16,1),nn.GELU(),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self,x):
        z=F.normalize(x,dim=1)
        return (z*(1+.2*self.gate(x).tanh())).flatten(1)


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==p.s.budget.GPU and torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data=torch.load(p.m.OUT/'train.pt',weights_only=True)
    x=torch.load(p.OUT/'post_b.pt',weights_only=True).cuda()
    b=F.normalize(data['target'].cuda())
    split=np.random.default_rng(301).permutation(len(data['places']))
    train,dev,held=[(v[:,None]*4+np.arange(4)).ravel() for v in (split[:200],split[200:390],split[390:])]
    xt,bt=x[train],b[train]
    ids=torch.arange(len(bt),device='cuda')
    sim=bt@bt.T
    neg=sim.masked_fill(ids[:,None]//4==ids[None,:]//4,-torch.inf).topk(8).indices
    heads={}
    for seed in p.m.SEEDS:
        torch.manual_seed(seed)
        h=Pool(xt.shape[1]).cuda()
        opt=torch.optim.AdamW(h.parameters(),lr=.001)
        for _ in range(256):
            q=torch.randint(len(bt),(64,),device='cuda')
            pos=q//4*4+(q%4+torch.randint(1,4,(64,),device='cuda'))%4
            n=neg[q,torch.randint(8,(64,),device='cuda')]
            u,v,t=F.normalize(h(xt[torch.cat((q,pos,n))])).chunk(3)
            margin=.95*(sim[q,pos]-sim[q,n])+.05*(u*(v-t)).sum(1)
            opt.zero_grad(set_to_none=True)
            F.softplus(-margin/.05).mean().backward()
            opt.step()
        heads[str(seed)]=h.eval()
    dr,_=p.evaluate(x[dev],b[dev],heads)
    w=max(p.WEIGHTS,key=lambda a:sum(dr[k][str(a)][2] for k in heads))
    hr,hits=p.evaluate(x[held],b[held],heads)
    out=Path('logs/chapter3_c_post_b_bounded_pool_v1')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'held_hits.npz',**hits)
    p.s.write(out/'summary.json',dict(weight=w,dev=dr,held=hr))
    print(w,{k:(hr[k][str(w)],hr[k]['0.05']) for k in heads})


if __name__=='__main__':
    main()
