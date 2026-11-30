"""Test whether learning from A+B near ties improves a single-image regional readout."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_post_b_rank_trace as trace

p, s, d = trace.p, trace.s, trace.d
OUT = Path('logs/chapter3_c_near_tie_channels_v1')


class ChannelReadout(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(channels, 64), nn.GELU(), nn.Linear(64, channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        gate = 1 + .25*self.net(x.mean((2,3))).tanh()
        return F.normalize((F.normalize(x,dim=1)*gate[:,:,None,None]).flatten(1))


def fit(x, base, seed, weighted):
    torch.manual_seed(seed)
    head = ChannelReadout(x.shape[1]).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=.001)
    ids = torch.arange(len(x),device=x.device)
    sim = base @ base.T
    neg = sim.masked_fill(ids[:,None]//4 == ids[None,:]//4,-torch.inf).topk(2).indices
    pos = ids[:,None]//4*4 + (ids[:,None]%4+torch.arange(1,4,device=x.device))%4
    anchor = ids[:,None,None].expand(-1,3,2).flatten()
    positive = pos[:,:,None].expand(-1,-1,2).flatten()
    negative = neg[:,None,:].expand(-1,3,-1).flatten()
    delta = sim[anchor,positive]-sim[anchor,negative]
    prob = (-delta.abs()/.02).softmax(0) if weighted else torch.ones_like(delta)/len(delta)
    for _ in range(256):
        k = torch.multinomial(prob,128,replacement=True)
        q,u,v = head(x[torch.cat((anchor[k],positive[k],negative[k]))]).chunk(3)
        margin = .95*delta[k]+.05*(q*(u-v)).sum(1)
        opt.zero_grad(set_to_none=True)
        F.softplus(-margin/.02).mean().backward()
        opt.step()
    return head.eval()


@torch.no_grad()
def evaluate(x, base, heads):
    ab = base @ base.T
    ids = torch.arange(len(x),device=x.device)
    same = ids[:,None]//4 == ids[None,:]//4
    pos = ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device=x.device))%4
    def hits(z):
        return z.gather(1,pos)>z.masked_fill(same,-torch.inf).amax(1,keepdim=True)
    orig = hits(ab)
    arrays = {'base':orig.cpu().numpy()}
    feats = {'equal':F.normalize(F.normalize(x,dim=1).flatten(1))}
    feats.update({name:h(x) for name,h in heads.items()})
    result = {}
    for name, z in feats.items():
        h = hits(.95*ab+.05*(z@z.T))
        fixed,lost = int((h&~orig).sum()),int((orig&~h).sum())
        arrays[name] = h.cpu().numpy()
        result[name] = [fixed,lost,fixed-lost]
    return result, arrays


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
    base = F.normalize(data['target'].cuda())
    split = np.random.default_rng(301).permutation(len(data['places']))
    train,dev,held = [(v[:,None]*4+np.arange(4)).ravel() for v in (split[:200],split[200:390],split[390:])]
    heads = {f'{arm}_{seed}':fit(x[train],base[train],seed,weighted)
             for arm,weighted in [('near',True),('uniform',False)] for seed in p.m.SEEDS}
    results = {}
    for tag,rows in [('dev',dev),('held',held)]:
        results[tag], arrays = evaluate(x[rows],base[rows],heads)
        np.savez_compressed(OUT/f'{tag}.npz',**arrays)
    assert results['held']['equal']==[3,4,-1]
    with np.load(trace.OUT/'fresh.npz') as prior:
        places = torch.from_numpy(prior['places'])
        expected = prior['0.05']==1
    args = s.rules.settings(True)
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    dataset=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    with torch.inference_mode():
        fx, fb = trace.fresh_data(places,bank,labels,dataset,args)
        results['fresh'], arrays = evaluate(fx.cuda(),F.normalize(fb.cuda()),heads)
    np.testing.assert_array_equal(arrays['equal'],expected)
    np.savez_compressed(OUT/'fresh.npz',**arrays)
    s.write(OUT/'summary.json',results)
    print(results,flush=True)


if __name__=='__main__':
    main()
