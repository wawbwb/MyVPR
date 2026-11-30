"""Learn local residual aggregation and compare aligned versus displaced assignments."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_mid_shared_metric as shared

m,s=shared.m,shared.s
OUT=Path('logs/chapter3_c_local_prototypes_v1')


class LocalPrototypes(nn.Module):
    def __init__(self,aligned):
        super().__init__()
        self.aligned=aligned
        self.project=nn.Conv2d(96,24,1,bias=False)
        self.centers=nn.Parameter(F.normalize(torch.randn(8,24)))

    def forward(self,x):
        tokens=F.normalize(self.project(x).flatten(2).transpose(1,2),dim=-1)
        centers=F.normalize(self.centers)
        assignment=(8*(tokens@centers.T)).softmax(2)
        if not self.aligned:
            # Same assignment mass and trainable parameters, attached to different cells.
            assignment=assignment.roll(7,dims=1)
        moments=assignment.transpose(1,2)@tokens
        residual=moments-assignment.sum(1)[:,:,None]*centers[None]
        return F.normalize(residual,dim=-1).flatten(1)


def fit(x,b,seed,aligned):
    torch.manual_seed(seed)
    net=LocalPrototypes(aligned).cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.001)
    ids=torch.arange(len(x),device=x.device)
    sim=b@b.T
    same=ids[:,None]//4==ids[None,:]//4
    neg=sim.masked_fill(same,-torch.inf).topk(8).indices
    for _ in range(256):
        q=torch.randint(len(x),(96,),device=x.device)
        p=q//4*4+(q%4+torch.randint(1,4,(96,),device=x.device))%4
        n=neg[q,torch.randint(8,(96,),device=x.device)]
        u,v,w=F.normalize(net(x[torch.cat((q,p,n))])).chunk(3)
        margin=.95*(sim[q,p]-sim[q,n])+.05*(u*(v-w)).sum(1)
        optim.zero_grad(set_to_none=True)
        F.softplus(-margin/.025).mean().backward()
        optim.step()
    return net.eval()


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(m.OUT/'train.pt',weights_only=True)
    x,b=data['x'].cuda(),F.normalize(data['target'].cuda())
    heads={f'{arm}_{seed}':fit(x,b,seed,aligned)
           for arm,aligned in [('aligned',True),('displaced',False)] for seed in m.SEEDS}
    s.readout.atomic_save(OUT/'weights.pt',{k:v.state_dict() for k,v in heads.items()})
    del x,b
    torch.cuda.empty_cache()
    report={}
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        assert np.array_equal(np.r_[g,q],np.arange(len(uniform)))
        inputs=torch.cat([torch.load(shared.symmetric.OUT/f'{tag}_gallery.pt',weights_only=True),
                          torch.load(m.OUT/f'{tag}_inputs.pt',weights_only=True)])
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(inputs),base)==len(inputs)
        hits=shared.evaluate(heads,inputs,base,q,g,truth)
        with np.load(shared.symmetric.OUT/f'{tag}_hits.npz') as old:
            hits['base']=old['base']
        old=hits['base']
        report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~old).sum(0).tolist(),
                            lost=(old&~v).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,report[tag],flush=True)


if __name__=='__main__':
    main()
