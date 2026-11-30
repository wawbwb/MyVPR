"""Compare fixed BoQ slot identities on pre-mined real cross-view triplets."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.chapter3_c_masked_ranking import prior, s

OUT = Path('logs/chapter3_c_paired_slot_identity_v1')


def mine(bank, places, gallery):
    rows = (4*places.sort().values[:, None] + torch.arange(3)).flatten()
    refs = 4*gallery + 3
    db = bank['values'][refs]
    groups = []
    for q in rows.split(64):
        sim = bank['values'][q] @ db.T
        pos = torch.searchsorted(gallery, q//4)
        assert torch.equal(gallery[pos], q//4)
        safe = torch.as_tensor(prior.graph.distance_metres(bank['coords'][q].numpy(),
                               bank['coords'][refs].numpy()) >= 25)
        safe.scatter_(1, pos[:, None], False)
        best, neg = sim.masked_fill(~safe, -torch.inf).max(1)
        margin = sim.gather(1, pos[:, None]).flatten() - best
        groups.extend(zip(q.tolist(), refs[pos].tolist(), refs[neg].tolist(), margin.tolist()))
    return groups


def extract(bank, needed, agg):
    slots = {}
    last = agg.boqs[-1]
    q, d = last.queries.shape[1], last.cross_attn.embed_dim
    for i, ids in enumerate(bank['batches']):
        indices = [j for j,r in enumerate(ids.tolist()) if r in needed and r not in slots]
        if not indices:
            continue
        path = prior.metric.CACHE/'training_cache'/f'{i:04d}.pt'
        data = torch.load(path, mmap=True, weights_only=True)
        # Validate the exact rows and both cached slot blocks against the bank descriptor.
        for ix in torch.tensor(indices).split(12):
            rows = ids[ix]
            tail = data['local'][:, -2*q*d-1:-1][ix].float().reshape(len(ix),2,q,d)
            second = last.norm_out(tail[:,1])
            joined = torch.cat((tail[:,0], second), dim=1)
            desc = F.normalize(agg.fc(joined.transpose(1,2)).flatten(1), dim=1)
            torch.testing.assert_close(desc, bank['values'][rows], atol=2e-5, rtol=1e-4)
            for r, value in zip(rows.tolist(), F.normalize(second, dim=-1)):
                slots[r] = value.clone()
    assert slots.keys() == needed
    return slots


def report(triplets, slots, name):
    records = []
    for q,p,n,g in triplets:
        a, b, c = slots[q], slots[p], slots[n]
        diff = b-c
        rng = np.random.default_rng(99000+q)
        # Same permutation for both candidates; each null is an actual decision rule.
        perms = torch.as_tensor(np.stack([rng.permutation(len(a)) for _ in range(16)]))
        matched = (a*diff).sum(-1).mean().item()
        shuffled = (a[perms]*diff).sum(-1).mean(-1).tolist()
        records.append([q,p,n,g,matched,*shuffled])
    arr = np.array(records)
    np.save(OUT/(name+'.npy'), arr)
    good = arr[:,3:] > 0
    base = good[:,0]
    def paired(pred):
        return {'fixed':int((pred & ~base).sum()),'lost':int((~pred & base).sum()),
                'correct':int(pred.sum())}
    real = good[:,1]
    null = good[:,2:]
    diff = (real.astype(float) - null.mean(1)).reshape(-1,3).mean(1)
    samples = np.random.default_rng(42).integers(len(diff),size=(4000,len(diff)))
    return dict(queries=len(arr), ties=int((arr[:,3:]==0).sum()), global_correct=int(base.sum()),
                real=paired(real), shuffle=[paired(v) for v in null.T],
                real_minus_shuffle_pp_ci=(100*np.quantile(diff[samples].mean(1), [.025,.975])).tolist())


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    path = prior.metric.OUT/'training_bank.pt'
    assert s.sha(path) == s.read(path.with_suffix('.json'))['sha256']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)), bank=s.sha(path),
                    seeds=[42,3107,99000],shuffles=16),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    bank = torch.load(path, mmap=True,weights_only=True)
    places = torch.unique(torch.cat(bank['batches'][:64])//4)
    places = places[np.random.default_rng(42).permutation(len(places))]
    train, hold = places.tensor_split([int(.6*len(places))])
    all_places = torch.arange(len(bank['values'])//4)
    gallery = all_places[~torch.isin(all_places,train)]
    extra = all_places[~torch.isin(all_places,places)]
    extra = extra[np.random.default_rng(3107).choice(len(extra),len(hold),replace=False)]
    groups = {k:mine(bank,v,gallery) for k,v in [('primary',hold),('replication',extra)]}
    needed = {r for group in groups.values() for row in group for r in row[:3]}
    print('unique images',len(needed),flush=True)
    model = s.intervention.build(s.rules.settings(True),torch.device('cpu')).eval()
    slots = extract(bank, needed, model.visual.aggregator)
    result = {k:report(v,slots,k) for k,v in groups.items()}
    result['gallery'] = len(gallery)
    s.write(OUT/'comparison.json',result)
    s.seal(OUT)
    s.verify(OUT)
    print(result,flush=True)


if __name__ == '__main__':
    main()
