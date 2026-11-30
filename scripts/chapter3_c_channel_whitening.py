"""Shared channel whitening on frozen BoQ descriptor matrices."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts import chapter3_c_depth_residual_factorial as d
s = graph.shared
OUT = Path('logs/chapter3_c_channel_whitening_v1')
ARMS = ('base','within','shuffled','diagonal','total')
LENGTH = .03


def fit(bank, places, cols):
    x = bank['values'][places[:,None]*4+torch.arange(4)].cuda().reshape(len(places),4,-1,cols)
    center = x.mean((0,1))
    maps = {}
    for arm in ARMS[1:]:
        samples = x
        if arm == 'shuffled':
            samples = torch.stack([x[:,j].roll(j*137,0) for j in range(4)],1)
        residual = samples - (center if arm == 'total' else samples.mean(1,keepdim=True))
        rows = residual.transpose(-1,-2).reshape(-1,center.shape[0])
        cov = rows.T @ rows / len(rows)
        if arm == 'diagonal':
            cov = cov.diag().diag()
        eig, vec = torch.linalg.eigh(cov)
        scale = (.5 + .5*eig.clamp_min(0)/eig.mean()).rsqrt()-1
        maps[arm] = (vec*scale) @ vec.T
    return center, maps


def transform(x, arm, center, maps):
    if arm == 'base':
        return x
    matrix = x.reshape(len(x),*center.shape)
    shift = (maps[arm] @ (matrix-center)).flatten(1)
    tangent = F.normalize(shift-x*(x*shift).sum(1,keepdim=True)/x.square().sum(1,keepdim=True),dim=1)
    result = F.normalize((1-LENGTH**2/2)*x+LENGTH*(1-LENGTH**2/4)**.5*tangent,dim=1)
    assert ((result-x).norm(dim=1)-LENGTH).abs().max() < 3e-5
    return result


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    cols = model.visual.aggregator.fc.out_features
    del model
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),length=LENGTH,columns=cols,arms=list(ARMS),seed=42),True)
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path) == s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = pool[np.random.default_rng(42).permutation(len(pool))]
    tr,hold = pool.tensor_split([int(.6*len(pool))])
    center, maps = fit(bank,tr,cols)
    x = bank['values'][hold[:,None]*4+torch.arange(4)].cuda()
    results = dict(train_places=len(tr),hold_places=len(hold),holdout={})
    ids = torch.arange(len(hold),device='cuda').repeat_interleave(3)
    for arm in ARMS:
        desc = transform(x.flatten(0,1),arm,center,maps).reshape_as(x)
        positives, margins = [], []
        for ref in range(4):
            scores = desc[:,[j for j in range(4) if j!=ref]].flatten(0,1) @ desc[:,ref].T
            pos = scores.gather(1,ids[:,None]).flatten()
            scores.scatter_(1,ids[:,None],-torch.inf)
            positives.append(pos)
            margins.append(pos-scores.max(1).values)
        results['holdout'][arm] = dict(positive=float(torch.cat(positives).mean()),margin=float(torch.cat(margins).mean()))
    del x,desc
    print(results,flush=True)
    del bank
    for tag,values,q,g,truth,archived,_ in graph.public_banks():
        hits = {}
        for arm in ARMS:
            db = torch.empty((len(g),values.shape[1]),device='cuda')
            for start in range(0,len(g),128):
                part = torch.from_numpy(values[g[start:start+128]]).cuda()
                db[start:start+len(part)] = transform(part,arm,center,maps)
            predictions = []
            for start in range(0,len(q),32):
                part = torch.from_numpy(values[q[start:start+32]]).cuda()
                scores = transform(part,arm,center,maps) @ db.T
                predictions.extend(scores.topk(10).indices.cpu().numpy())
            hits[arm] = np.array([[np.isin(pred[:k],gt).any() for k in (1,10)] for pred,gt in zip(predictions,truth)])
            del db
        assert hits['base'][:,0].tolist() == archived
        report = {}
        for arm,h in hits.items():
            report[arm] = dict(correct=h.sum(0).tolist(),fixed=(h & ~hits['base']).sum(0).tolist(),lost=(~h & hits['base']).sum(0).tolist())
        results[tag] = dict(queries=len(q),arms=report)
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        print(tag,results[tag],flush=True)
    s.write(OUT/'summary.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__ == '__main__':
    main()
