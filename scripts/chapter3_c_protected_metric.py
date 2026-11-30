"""Compare protected and original objectives for the same symmetric residual network."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_bounded_metric as prior

m,s = prior.m,prior.s
OUT = Path('logs/chapter3_c_protected_metric_v1')


def train(x,seed):
    torch.manual_seed(seed)
    net = prior.MetricResidual(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0002)
    ids = torch.arange(len(x),device=x.device)
    sim = x@x.T
    negatives = sim.masked_fill(ids[:,None]//4==ids[None,:]//4,-torch.inf).topk(8).indices
    for _ in range(256):
        q = torch.randint(len(x),(64,),device=x.device)
        p = q//4*4+(q%4+torch.randint(1,4,(64,),device=x.device))%4
        n = negatives[q,torch.randint(8,(64,),device=x.device)]
        original = x[torch.cat((q,p,n))]
        adjusted = net(original)
        a,b,c = adjusted.chunk(3)
        before = sim[q,p]-sim[q,n]
        after = (a*(b-c)).sum(1)
        correct = before>0
        # Preserve the smaller of the original positive margin and 0.02.
        protect = F.relu(before.clamp(max=.02)-after)
        repair = F.softplus(-after/.02)
        loss = ((protect*100*correct).sum()/correct.sum().clamp_min(1)
                + (repair*~correct).sum()/(~correct).sum().clamp_min(1)
                + 5*(original-adjusted).square().sum(1).mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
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
    data = torch.load(m.OUT/'train.pt',weights_only=True)
    x = F.normalize(data['target'].cuda())
    heads = {str(seed):train(x,seed) for seed in m.SEEDS}
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in heads.items()})
    del x
    torch.cuda.empty_cache()
    report = {}
    with torch.inference_mode():
        for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
            base = np.empty_like(uniform)
            assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
            gallery,queries = base[g],base[q]
            with np.load(prior.OUT/f'{tag}_hits.npz') as previous:
                baseline = prior.hits(gallery,queries,truth,None)
                np.testing.assert_array_equal(baseline,previous['base'])
                hits = {'base':baseline}
                for seed,h in heads.items():
                    hits[f'protected_{seed}'] = prior.hits(gallery,queries,truth,h)
                    hits[f'original_{seed}'] = previous[f'true_{seed}']
            np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
            report[tag] = {k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                                  lost=(baseline&~v).sum(0).tolist()) for k,v in hits.items()}
            s.write(OUT/'summary.json',report)
            print(tag,report[tag],flush=True)


if __name__=='__main__':
    main()
