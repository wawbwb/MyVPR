"""Separate the scene mean from horizontal, vertical and diagonal contrasts."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_near_tie_channels as prior

p, s, d = prior.p, prior.s, prior.d
OUT = Path('logs/chapter3_c_spatial_contrast_readout_v1')


def components(x):
    basis = x.new_tensor([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
    # Transform the four channel-normalized regional descriptors orthogonally.
    return F.normalize(x,dim=1).flatten(2) @ basis.T


class ContrastReadout(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Sequential(nn.Linear(channels+3,32),nn.GELU(),nn.Linear(32,3))
        nn.init.zeros_(self.weight[-1].weight)
        nn.init.zeros_(self.weight[-1].bias)

    def forward(self,x):
        z = components(x)
        side = z[:,:,1:]
        signal = torch.cat((z[:,:,0],side.norm(dim=1)),dim=1)
        side = side * (2*self.weight(signal).sigmoid())[:,None,:]
        return F.normalize(torch.cat((z[:,:,:1],side),dim=2).flatten(1))


def learn(x,b,seed):
    torch.manual_seed(seed)
    net = ContrastReadout(x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    ids = torch.arange(len(x),device=x.device)
    sim = b@b.T
    neg = sim.masked_fill(ids[:,None]//4==ids[None,:]//4,-torch.inf).topk(8).indices
    for _ in range(256):
        q = torch.randint(len(x),(128,),device=x.device)
        pos = q//4*4+(q%4+torch.randint(1,4,(128,),device=x.device))%4
        n = neg[q,torch.randint(8,(128,),device=x.device)]
        u,v,t = net(x[torch.cat((q,pos,n))]).chunk(3)
        margin = .95*(sim[q,pos]-sim[q,n]) + .05*(u*(v-t)).sum(1)
        opt.zero_grad(set_to_none=True)
        F.softplus(-margin/.02).mean().backward()
        opt.step()
    return net.eval()


class Fixed(nn.Module):
    def __init__(self, first, end):
        super().__init__()
        self.first, self.end = first,end

    def forward(self,x):
        return F.normalize(components(x)[:,:,self.first:self.end].flatten(1))


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data = torch.load(p.m.OUT/'train.pt',weights_only=True)
    x = torch.load(p.OUT/'post_b.pt',weights_only=True).cuda()
    b = F.normalize(data['target'].cuda())
    split = np.random.default_rng(301).permutation(len(data['places']))
    train,dev,held = [(v[:,None]*4+np.arange(4)).ravel() for v in (split[:200],split[200:390],split[390:])]
    heads = {'mean':Fixed(0,1),'contrast':Fixed(1,4),'identity':Fixed(0,4)}
    heads.update({str(seed):learn(x[train],b[train],seed) for seed in p.m.SEEDS})
    report = {}
    def record(tag, inputs, base):
        report[tag], arrays = prior.evaluate(inputs,base,heads)
        np.testing.assert_array_equal(arrays['equal'],arrays['identity'])
        np.savez_compressed(OUT/f'{tag}.npz',**arrays)
    record('dev',x[dev],b[dev])
    record('held',x[held],b[held])
    args = s.rules.settings(True)
    bank = torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule = s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels = {int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    dataset = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    with np.load(prior.trace.OUT/'fresh.npz') as old:
        places = torch.from_numpy(old['places'])
    with torch.inference_mode():
        fx,fb = prior.trace.fresh_data(places,bank,labels,dataset,args)
        record('fresh',fx.cuda(),F.normalize(fb.cuda()))
    assert report['fresh']['equal']==[4,1,3]
    s.write(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
