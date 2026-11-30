"""Exact leave-one-column-out retrieval audit on frozen multi-view descriptors."""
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
OUT = Path('logs/chapter3_c_column_marginal_v1')
ARMS = ('base','energy','marginal','permuted')
LENGTH = .12


def audit(bank,places,cols):
    values = bank['values'][places[:,None]*4+torch.arange(4)].cuda()
    matrices = values.reshape(len(places),4,-1,cols)
    ids = torch.arange(len(places),device='cuda').repeat_interleave(3)
    mrr, margin, correct = [], [], []
    for col in range(-1,cols):
        masked = matrices.clone()
        if col >= 0:
            masked[:,:,:,col] = 0
        desc = F.normalize(masked.flatten(2),dim=2)
        ranks, gaps = [], []
        for ref in range(4):
            qry = desc[:,[i for i in range(4) if i!=ref]].flatten(0,1)
            scores = qry @ desc[:,ref].T
            positive = scores.gather(1,ids[:,None])
            ranks.append(1+(scores>positive).sum(1))
            scores.scatter_(1,ids[:,None],-torch.inf)
            gaps.append(positive[:,0]-scores.max(1).values)
        r = torch.cat(ranks)
        mrr.append(r.float().reciprocal().mean())
        margin.append(torch.cat(gaps).mean())
        correct.append(int((r==1).sum()))
    mrr, margin = torch.stack(mrr), torch.stack(margin)
    return mrr[0]-mrr[1:], margin[0]-margin[1:], correct


def rank_corr(a,b):
    def midrank(x):
        return (x[:,None]>x).float().sum(1)+.5*(x[:,None]==x).float().sum(1)
    return float(torch.corrcoef(torch.stack([midrank(a),midrank(b)]))[0,1])


def transform(x, arm, cols, perm, params):
    if arm == 'base':
        return x
    matrix = x.reshape(len(x),-1,cols)
    if arm == 'energy':
        weight = -matrix.square().sum(1)
    else:
        weight = params if arm=='marginal' else params[perm]
    shift = (matrix*weight.reshape(-1,1,cols)).flatten(1)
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
    perm = torch.randperm(cols,generator=torch.Generator().manual_seed(42)).cuda()
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),length=LENGTH,columns=cols,arms=list(ARMS),seed=42),True)
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path) == s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = pool[np.random.default_rng(42).permutation(len(pool))]
    tr,hold = pool.tensor_split([int(.6*len(pool))])
    params,train_margin,train_correct = audit(bank,tr,cols)
    held,held_margin,held_correct = audit(bank,hold,cols)
    report = dict(train_places=len(tr),hold_places=len(hold),columns=cols,
                  mrr_spearman=rank_corr(params,held),margin_spearman=rank_corr(train_margin,held_margin),
                  train_correct=train_correct,hold_correct=held_correct,
                  train_mrr_change=params.tolist(),hold_mrr_change=held.tolist(),
                  train_margin_change=train_margin.tolist(),hold_margin_change=held_margin.tolist())
    print('holdout',report['mrr_spearman'],report['margin_spearman'],flush=True)
    results = {'training_place_audit':report}
    del bank
    for tag,values,q,g,truth,archived,_ in graph.public_banks():
        hits = {}
        for arm in ARMS:
            db = torch.empty((len(g),values.shape[1]),device='cuda')
            for start in range(0,len(g),128):
                part = torch.from_numpy(values[g[start:start+128]]).cuda()
                db[start:start+len(part)] = transform(part,arm,cols,perm,params)
            predictions = []
            for start in range(0,len(q),32):
                part = torch.from_numpy(values[q[start:start+32]]).cuda()
                scores = transform(part,arm,cols,perm,params) @ db.T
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
