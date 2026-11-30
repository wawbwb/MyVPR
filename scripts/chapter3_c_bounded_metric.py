"""Train and audit a bounded symmetric metric residual on regional A+B descriptors."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_mid_layout as m

s = m.s
OUT = Path('logs/chapter3_c_bounded_metric_v1')


class MetricResidual(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(dimension,32,bias=False), nn.GELU(),
                                      nn.Linear(32,dimension,bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, z):
        r = self.residual(z)
        r = r - z*(r*z).sum(1,keepdim=True)
        scale = (r.norm(dim=1,keepdim=True)/.035).clamp_min(1)
        return F.normalize(z+r/scale)


def train(x,seed, shuffled):
    torch.manual_seed(seed)
    net = MetricResidual(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0002)
    ids = torch.arange(len(x),device=x.device)
    table = ids.reshape(-1,4)
    if shuffled:
        table = torch.stack([col.roll(137*i) for i,col in enumerate(table.T)],dim=1)
    group = torch.empty_like(ids)
    group[table.flatten()] = ids//4
    sim = x@x.T
    exclude = (group[:,None]==group[None,:]) | (ids[:,None]//4==ids[None,:]//4)
    negatives = sim.masked_fill(exclude,-torch.inf).topk(8).indices
    for _ in range(256):
        q = torch.randint(len(x),(64,),device=x.device)
        p = table[group[q],(q%4+torch.randint(1,4,(64,),device=x.device))%4]
        n = negatives[q,torch.randint(8,(64,),device=x.device)]
        original = x[torch.cat((q,p,n))]
        adjusted = net(original)
        a,b,c = adjusted.chunk(3)
        margin = (a*(b-c)).sum(1)
        loss = F.softplus(-margin/.05).mean() + 5*(original-adjusted).square().sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net.eval()


def hits(gallery,queries,truth,model):
    def encode(z):
        return z if model is None else model(F.normalize(z))
    db = torch.empty(gallery.shape,device='cuda',dtype=torch.float32)
    for start in range(0,len(gallery),256):
        db[start:start+256] = encode(torch.from_numpy(gallery[start:start+256]).cuda())
    matches = []
    for start in range(0,len(queries),48):
        block = encode(torch.from_numpy(queries[start:start+48]).cuda())
        top = (block@db.T).topk(10).indices.cpu().numpy()
        for row,gt in zip(top,truth[start:start+len(block)]):
            matches.append([np.isin(row[:k],gt).any() for k in (1,10)])
    return np.asarray(matches)


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data = torch.load(m.OUT/'train.pt',weights_only=True)
    train_x = F.normalize(data['target'].cuda())
    checkpoint = OUT/'weights.pt'
    if checkpoint.exists():
        heads = {}
        for name,state in torch.load(checkpoint,weights_only=True,map_location='cpu').items():
            head = MetricResidual(train_x.shape[1]).cuda()
            head.load_state_dict(state)
            heads[name] = head.eval()
    else:
        heads = {f'{name}_{seed}':train(train_x,seed,shuffle)
                 for name,shuffle in [('true',False),('shuffled',True)] for seed in m.SEEDS}
        s.readout.atomic_save(checkpoint,{name:h.state_dict() for name,h in heads.items()})
    del train_x
    torch.cuda.empty_cache()
    report = {}
    with torch.inference_mode():
        for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
            base = np.empty_like(uniform)
            assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
            gallery,queries = base[g],base[q]
            result = {name:hits(gallery,queries,truth,h) for name,h in [('base',None),*heads.items()]}
            baseline = result['base']
            old = np.load(Path('logs/chapter3_c_mid_regional_fit_v1')/f'{tag}_predicted.npz')
            np.testing.assert_array_equal(baseline,old['base'])
            report[tag] = {k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                                  lost=(baseline&~v).sum(0).tolist()) for k,v in result.items()}
            np.savez_compressed(OUT/f'{tag}_hits.npz',**result)
            s.write(OUT/'summary.json',report)
            print(tag,{k:v['correct'] for k,v in report[tag].items()},flush=True)


if __name__=='__main__':
    main()
