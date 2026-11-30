"""Place-disjoint probe of single-image prediction of retrieval correction utility."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_local_specificity as c


@torch.no_grad()
def outcomes(x, base, head):
    aux = F.normalize(head(x))
    sim = base @ base.T
    fused = .95*sim + .05*(aux @ aux.T)
    idx = torch.arange(len(x), device=x.device)
    changes = []
    margins = []
    for v in range(1,4):
        positive = idx//4*4 + (idx%4+v)%4
        mask = idx[:,None]//4 == idx[None,:]//4
        def margin(scores):
            return scores[idx,positive] - scores.masked_fill(mask,-torch.inf).amax(1)
        before, after = margin(sim), margin(fused)
        changes.append((after>0).float()-(before>0).float())
        # Smooth proxy for crossing the first-rank decision boundary.
        margins.append((after/.02).sigmoid()-(before/.02).sigmoid())
    return torch.stack(changes,1), torch.stack(margins,1).mean(1)


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == c.s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = torch.load(c.m.OUT/'train.pt', weights_only=True)
    groups = np.random.default_rng(301).permutation(len(data['places']))
    assert len(set(data['places'].tolist())) == len(groups)
    def subset(p):
        ids = (p[:,None]*4+np.arange(4)).ravel()
        return data['x'][ids].cuda(), F.normalize(data['target'][ids].cuda())
    train,b = subset(groups[:200])
    dev,bd = subset(groups[200:390])
    test,bt = subset(groups[390:])
    labels = c.supervision(train,b)
    out = Path('logs/chapter3_c_single_image_utility_v1')
    out.mkdir(exist_ok=True)
    report = {}
    for seed in c.m.SEEDS:
        head = c.fit(train,labels,seed)
        _,target = outcomes(dev,bd,head)
        changes,_ = outcomes(test,bt,head)
        torch.manual_seed(seed)
        gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96,16),
                             nn.GELU(), nn.Linear(16,1)).cuda()
        opt = torch.optim.AdamW(gate.parameters(), lr=.001)
        for _ in range(100):
            ix = torch.randint(len(dev),(96,),device='cuda')
            loss = F.mse_loss(gate(dev[ix]).flatten(),target[ix]/target.std().clamp_min(1e-6))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            enabled = gate(test).flatten()>0
            rate = enabled.float().mean().item()
            subset_changes = changes[enabled]
            fixed = int((subset_changes>0).sum())
            lost = int((subset_changes<0).sum())
            report[str(seed)] = dict(queries=len(test), trials=changes.numel(), enabled=rate,
                fixed=fixed,lost=lost,net=fixed-lost,always=int(changes.sum()),
                random_expected=rate*changes.sum().item(),oracle_fixed=int((changes>0).sum()),
                always_lost=int((changes<0).sum()))
            np.savez_compressed(out/f'{seed}.npz',places=data['places'][groups[390:]].numpy(),
                                changes=changes.cpu().numpy(),enabled=enabled.cpu().numpy())
        c.s.write(out/'summary.json',report)
        print(seed,report[str(seed)],flush=True)


if __name__ == '__main__':
    main()
