"""Deployable gate on raw full-gallery scores, with a protocol-matched GPS sensitivity check."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_paired_slot_identity as prev

s, prior = prev.s, prev.prior
OUT = Path('logs/chapter3_c_slot_gap_gate_v1')
QUANTILES = [.01, .02, .05, .10]


def retrieve(bank, gallery, places):
    refs = 4*gallery + 3
    db = bank['values'][refs]
    results = {'raw': [], 'filtered': []}
    for rows in (4*places.sort().values[:,None]+torch.arange(3)).flatten().split(64):
        sim = bank['values'][rows] @ db.T
        keep = torch.as_tensor(prior.graph.distance_metres(bank['coords'][rows].numpy(),
                               bank['coords'][refs].numpy()) >= 25)
        keep.scatter_(1, torch.searchsorted(gallery, rows//4)[:,None], True)
        for name, scores in [('raw', sim), ('filtered', sim.masked_fill(~keep,-torch.inf))]:
            values, indices = scores.topk(2, dim=1)
            gap = values[:,0]-values[:,1]
            results[name].append(np.column_stack([rows, refs[indices], gap]))
    return {k:np.concatenate(v) for k,v in results.items()}


def evaluate(rows, threshold, scores):
    base = rows[:,0].astype(int)//4 == rows[:,1].astype(int)//4
    second = rows[:,0].astype(int)//4 == rows[:,2].astype(int)//4
    active = rows[:,3] <= threshold
    changed = np.zeros((len(rows),17),bool)
    for i in np.flatnonzero(active):
        changed[i] = scores[tuple(rows[i,:3].astype(int))] < 0
    correct = np.where(changed, second[:,None], base[:,None])
    real = correct[:,0]
    gain = (real.astype(float)-base).reshape(-1,3).mean(1)
    control = (real.astype(float)-correct[:,1:].mean(1)).reshape(-1,3).mean(1)
    boot = np.random.default_rng(51).integers(len(gain),size=(3000,len(gain)))
    def interval(x):
        return (100*np.quantile(x[boot].mean(1),[.025,.975])).tolist()
    return dict(n=len(rows), base=int(base.sum()), corrected=int((real & ~base).sum()),
                lost=int((~real & base).sum()), correct=int(real.sum()), active=int(active.sum()),
                top2_ceiling=int((base|second).sum()), shuffle_correct=correct[:,1:].sum(0).tolist(),
                gain_ci_pp=interval(gain), identity_vs_shuffle_ci_pp=interval(control))


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    path = prior.metric.OUT/'training_bank.pt'
    digest = s.sha(path)
    assert digest == s.read(path.with_suffix('.json'))['sha256']
    s.open_contract(OUT, dict(code=s.code_hash(Path(__file__)),bank=digest,quantiles=QUANTILES,
                    prior_code=s.code_hash(Path(prev.__file__))),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'comparison.json'))
        return
    bank = torch.load(path,mmap=True,weights_only=True)
    places = torch.unique(torch.cat(bank['batches'][:64])//4)
    places = places[np.random.default_rng(42).permutation(len(places))]
    train, hold = places.tensor_split([int(.6*len(places))])
    all_places = torch.arange(len(bank['values'])//4)
    gallery = all_places[~torch.isin(all_places,train)]
    extra = all_places[~torch.isin(all_places,places)]
    old = extra[np.random.default_rng(3107).choice(len(extra),len(hold),replace=False)]
    cal = torch.cat((hold,old))
    test = gallery[~torch.isin(gallery,cal)]
    parts = [retrieve(bank,gallery,p) for p in (cal,test)]
    thresholds = {k:np.quantile(v[:,3],QUANTILES) for k,v in parts[0].items()}
    triples = {tuple(row[:3].astype(int)) for part in parts for k,arr in part.items()
               for row in arr[arr[:,3]<=thresholds[k][-1]]}
    agg = s.intervention.build(s.rules.settings(True),torch.device('cpu')).eval().visual.aggregator
    slots = prev.extract(bank,{r for triple in triples for r in triple},agg)
    scores = {}
    for key in sorted(triples):
        q,a,b = key
        v = slots[q]
        diff = slots[a]-slots[b]
        rng = np.random.default_rng(99000+q)
        perms = np.stack([np.arange(len(v))]+[rng.permutation(len(v)) for _ in range(16)])
        scores[key] = (v[perms]*diff).sum(-1).mean(-1).numpy()
    summary = {}
    np.savez_compressed(OUT/'predictions.npz',triples=np.array(sorted(scores)),
        local_margin=np.stack([scores[k] for k in sorted(scores)]),
        **{f'{i}_{k}':arr for i,part in enumerate(parts) for k,arr in part.items()})
    for k, cuts in thresholds.items():
        candidates = [-1.,*cuts.tolist()]
        trials = [evaluate(parts[0][k],t,scores) for t in candidates]
        best = int(np.argmax([x['correct'] for x in trials]))
        active = 1+int(np.argmax([x['correct'] for x in trials[1:]]))
        summary[k] = dict(candidates=candidates, cal_correct=[x['correct'] for x in trials],
                          selected=candidates[best], test=evaluate(parts[1][k],candidates[best],scores),
                          best_active=candidates[active],test_active=evaluate(parts[1][k],candidates[active],scores))
    s.write(OUT/'comparison.json',summary)
    s.seal(OUT)
    s.verify(OUT)
    print(summary,flush=True)


if __name__ == '__main__':
    main()
