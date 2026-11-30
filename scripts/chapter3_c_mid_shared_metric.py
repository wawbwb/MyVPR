"""Train the middle-layer branch explicitly for shared cross-view retrieval."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_mid_symmetric as symmetric

m, s = symmetric.m, symmetric.s
OUT = Path('logs/chapter3_c_mid_shared_metric_v1')


def train(x, seed):
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Conv2d(96, 32, 1), nn.GELU(),
                         nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.GELU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 128)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    for _ in range(256):
        places = rng.choice(len(x)//4, size=64, replace=False)
        a = rng.integers(4, size=64)
        b = (a + rng.integers(1, 4, size=64)) % 4
        u, v = F.normalize(head(x[places*4+a])), F.normalize(head(x[places*4+b]))
        sim = u @ v.T / .07
        target = torch.arange(len(places), device='cuda')
        loss = (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return head.eval()


@torch.inference_mode()
def evaluate(heads, x, base, q, g, truth):
    db = torch.from_numpy(base[g]).cuda()
    result = {}
    for seed, head in heads.items():
        aux = torch.cat([F.normalize(head(t.cuda())) for t in x.split(64)])
        aux_db = aux[g].contiguous()
        hits = []
        for i in range(0, len(q), 48):
            ids = q[i:i+48]
            score = .95 * (torch.from_numpy(base[ids]).cuda() @ db.T) + .05 * (aux[ids] @ aux_db.T)
            for row, gt in zip(score.topk(10).indices.cpu().numpy(), truth[i:i+len(ids)]):
                hits.append([np.isin(row[:k], gt).any() for k in (1, 10)])
        result[str(seed)] = np.array(hits)
    return result


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    data = torch.load(m.OUT/'train.pt', weights_only=True)
    train_x = data['x'].cuda()
    heads = {seed: train(train_x, seed) for seed in m.SEEDS}
    s.readout.atomic_save(OUT/'weights.pt', {k: h.state_dict() for k,h in heads.items()})
    summary = {}
    for tag, uniform, q, g, truth, _, _ in m.graph.public_banks():
        assert np.array_equal(np.r_[g,q], np.arange(len(uniform)))
        x = torch.cat([torch.load(symmetric.OUT/f'{tag}_gallery.pt', weights_only=True),
                       torch.load(m.OUT/f'{tag}_inputs.pt', weights_only=True)])
        base = np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(x),base) == len(x)
        hits = evaluate(heads, x, base, q, g, truth)
        hits['base'] = np.load(symmetric.OUT/f'{tag}_hits.npz')['base']
        np.savez_compressed(OUT/f'{tag}_hits.npz', **hits)
        summary[tag] = {k: v.sum(0).tolist() for k,v in hits.items()}
        s.write(OUT/'summary.json', summary)
        print(tag, summary[tag], flush=True)


if __name__ == '__main__':
    main()
