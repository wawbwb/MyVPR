"""Cross-view local specificity pooling for the fixed regional A+B representation."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_mid_shared_metric as shared

m, s = shared.m, shared.s
OUT = Path('logs/chapter3_c_local_specificity_v1')


@torch.no_grad()
def supervision(x, base):
    tokens = F.normalize(x.flatten(2).transpose(1, 2), dim=-1)
    ids = torch.arange(len(x), device=x.device)
    same = ids[:, None] // 4 == ids[None, :] // 4
    base = F.normalize(base)
    negatives = (base @ base.T).masked_fill(same, -torch.inf).argmax(1)
    strength = []
    for rows in ids.split(128):
        anchor = tokens[rows]
        others = [rows//4*4 + (rows%4+k)%4 for k in (1, 2, 3)]
        pos = torch.stack([(anchor @ tokens[j].transpose(1,2)).amax(2) for j in others]).median(0).values
        neg = (anchor @ tokens[negatives[rows]].transpose(1,2)).amax(2)
        strength.append(((pos-neg)/.10).softmax(1))
    return torch.cat(strength)


class LocalPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(96,32,1), nn.GELU(),
                                   nn.Conv2d(32,32,3,padding=1,groups=32), nn.GELU())
        self.score = nn.Conv2d(32,1,1)
        self.out = nn.Linear(32,128)

    def encode(self, x):
        h = self.local(x)
        weights = self.score(h).flatten(1).log_softmax(1)
        return self.out((h.flatten(2)*weights.exp()[:,None]).sum(2)), weights

    def forward(self, x):
        return self.encode(x)[0]


def fit(x, labels, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    head = LocalPool().cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    for _ in range(256):
        places = rng.choice(len(x)//4, 64, replace=False)
        a = rng.integers(4, size=64)
        b = (a+rng.integers(1,4,size=64))%4
        ids = np.r_[4*places+a,4*places+b]
        z, logw = head.encode(x[ids])
        u,v = F.normalize(z).chunk(2)
        logits = u @ v.T / .07
        target = torch.arange(64,device=x.device)
        loss = (F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))/2
        loss = loss + F.kl_div(logw,labels[ids],reduction='batchmean')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return head.eval()


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    data = torch.load(m.OUT/'train.pt', weights_only=True)
    assert len(data['x']) == 4*len(data['places'])
    x = data['x'].cuda()
    labels = supervision(x,data['target'].cuda())
    perm = torch.rand(labels.shape,generator=torch.Generator().manual_seed(874)).argsort(1).cuda()
    heads = {f'{arm}_{seed}':fit(x,y,seed) for seed in m.SEEDS
             for arm,y in [('true',labels),('shuffle',labels.gather(1,perm))]}
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in heads.items()})
    report = {}
    for tag, uniform, q, g, truth, _, _ in m.graph.public_banks():
        assert np.array_equal(np.r_[g,q], np.arange(len(uniform)))
        inputs = torch.cat([torch.load(shared.symmetric.OUT/f'{tag}_gallery.pt',weights_only=True),
                            torch.load(m.OUT/f'{tag}_inputs.pt',weights_only=True)])
        base = np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(inputs),base) == len(inputs)
        hits = shared.evaluate(heads,inputs,base,q,g,truth)
        hits['base'] = np.load(shared.symmetric.OUT/f'{tag}_hits.npz')['base']
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        report[tag] = {k:v.sum(0).tolist() for k,v in hits.items()}
        s.write(OUT/'summary.json',report)
        print(tag,report[tag],flush=True)


if __name__ == '__main__':
    main()
