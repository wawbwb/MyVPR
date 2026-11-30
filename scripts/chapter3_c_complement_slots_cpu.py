"""Frozen paired spatial bias test on the established A+B validation split."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.chapter3_c_masked_ranking import prior, spatial, s

OUT = Path('logs/chapter3_c_complement_slots_v1')


def readouts(agg, features, perm):
    x = agg.proj_c(s.context.native_feature_layout(features.contiguous()))
    x = agg.norm_input(x.flatten(2).transpose(1, 2))
    x, first, _ = agg.boqs[0](x)
    last = agg.boqs[1]
    x = last.encoder(x)
    q = last.queries.repeat(len(x), 1, 1)
    q = last.norm_q(q + last.self_attn(q, q, q)[0])
    second, attn = last.cross_attn(q, x, x, average_attn_weights=False)
    spatial_weights = attn.mean(1)
    b, h, slots, cells = attn.shape
    coverage = (spatial_weights.sum(1, keepdim=True) - spatial_weights) / (slots - 1)
    bias = -.25 * ((coverage - coverage.mean(-1, keepdim=True)) /
                   coverage.std(-1, keepdim=True).clamp_min(1e-10)).clamp(-3, 3)
    bias[:, ::2] = 0
    shuffled = bias.gather(2, perm[:, None].expand_as(bias))

    def project(out):
        joined = torch.cat((first, last.norm_out(out)), dim=1)
        return F.normalize(agg.fc(joined.transpose(1, 2)).flatten(1), dim=1)

    values = [project(second)]
    for change in (bias, shuffled):
        mask = change[:, None].expand(-1, h, -1, -1).reshape(b*h, slots, cells)
        out = last.cross_attn(q, x, x, attn_mask=mask, average_attn_weights=False)[0]
        values.append(project(out))
    mass = spatial_weights.reshape(b, slots, 2, 10, 2, 10).sum((3, 5)).reshape(b, slots, 4)
    counts = F.one_hot(mass.argmax(2), 4).sum(1)
    overlap = (counts * (counts - 1)).sum(1) / (slots * (slots - 1))
    return values, mass.mean(1), overlap


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(os.environ.get('SLOT_DEVICE', 'cpu'))
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.18)
    bankfile = prior.metric.OUT/'training_bank.pt'
    assert s.sha(bankfile) == s.read(bankfile.with_suffix('.json'))['sha256']
    s.open_contract(OUT, dict(code=s.code_hash(Path(__file__)), strength=.25, seed=42,
                              bank=s.sha(bankfile)), True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    bank = torch.load(bankfile, mmap=True, weights_only=True)
    places = torch.unique(torch.cat(bank['batches'][:64])//4)
    places = places[np.random.default_rng(42).permutation(len(places))]
    split = int(.6*len(places))
    train, hold = places[:split], places[split:]
    gallery = torch.arange(len(bank['values'])//4)
    gallery = gallery[~torch.isin(gallery, train)]
    refs = 4*gallery + 3
    db = bank['values'][refs].to(device)
    model = s.intervention.build(s.rules.settings(True), device).eval()
    grid = (torch.arange(20, device=device)//10)[:, None]*2 + torch.arange(20, device=device)//10
    seen = set()
    records = []
    for i in range(64):
        path = spatial.OUT/'training_cache'/f'{i:04d}.pt'
        ids = bank['batches'][i]
        chosen = []
        for j, row in enumerate(ids.tolist()):
            if row not in seen and row//4 in hold and row%4 != 3:
                chosen.append(j)
                seen.add(row)
        if not chosen:
            continue
        assert s.sha(path) == s.read(path.with_suffix('.json'))['sha256']
        data = torch.load(path, mmap=True, weights_only=True)
        for ix in torch.tensor(chosen).split(6):
            rows = ids[ix]
            v = data['features'][ix].to(device)
            perm = torch.tensor(np.stack([np.random.default_rng(71000+int(r)).permutation(400)
                                          for r in rows]), device=device)
            truth = torch.searchsorted(gallery, rows//4).to(device)
            safe = torch.as_tensor(prior.graph.distance_metres(bank['coords'][rows].numpy(),
                                   bank['coords'][refs].numpy()) >= 25, device=device)
            safe.scatter_(1, truth[:, None], False)
            for quadrant in range(-1, 4):
                z = v if quadrant < 0 else v.masked_fill((grid == quadrant)[None, None], 0)
                values, mass, overlap = readouts(model.visual.aggregator, z, perm)
                if quadrant < 0:
                    torch.testing.assert_close(values[0].cpu(), bank['values'][rows], atol=2e-5, rtol=1e-4)
                for mode, desc in enumerate(values):
                    sim = desc @ db.T
                    pos = sim.gather(1, truth[:, None])
                    margin = pos[:, 0] - sim.masked_fill(~safe, -torch.inf).amax(1)
                    rank = 1 + ((sim > pos) & safe).sum(1)
                    records.extend(torch.column_stack((rows.to(device), torch.full_like(rank, quadrant),
                        torch.full_like(rank, mode), rank, margin, overlap, mass)).cpu().tolist())
        if i%8 == 0:
            print('batch', i, 'queries', len(seen), flush=True)
    assert len(seen) == 3*len(hold)
    raw = np.asarray(records)
    raw = raw[np.lexsort((raw[:,2], raw[:,1], raw[:,0]))].reshape(len(seen),5,3,10)
    np.save(OUT/'paired.npy', raw)
    base = raw[:,0,0]
    top = 1 + base[:,6:].argmax(1)
    high = base[:,5] >= np.median(base[:,5])
    rng = np.random.default_rng(42)
    boots = rng.integers(len(hold), size=(3000,len(hold)))
    metrics = {}
    for name, arr, keep in [('clean',raw[:,0],np.ones(len(raw),bool)), ('overlap',raw[:,0],high),
                            ('peak_mask',raw[np.arange(len(raw)),top],np.ones(len(raw),bool))]:
        good = arr[:,:,3] == 1
        delta = (arr[:,1,4]-arr[:,2,4])*keep
        by_place = delta.reshape(-1,3).sum(1)
        weight = keep.reshape(-1,3).sum(1)
        ci = np.quantile(by_place[boots].sum(1)/weight[boots].sum(1), [.025,.975])
        metrics[name] = dict(n=int(keep.sum()),correct=good[keep].sum(0).tolist(),
            fixed=(~good[keep,0,None] & good[keep]).sum(0).tolist(),
            lost=(good[keep,0,None] & ~good[keep]).sum(0).tolist(),
            margin=arr[keep,:,4].mean(0).tolist(),true_minus_shuffle_ci=ci.tolist())
    gold = raw[:,1:,0,4]
    peak = gold[np.arange(len(raw)),top-1]
    report = dict(queries=len(raw), gallery=len(refs), median_overlap=float(np.median(base[:,5])),
                  peak_mask_margin_loss=float((base[:,4]-peak).mean()),
                  other_mask_margin_loss=float((base[:,4]-(gold.sum(1)-peak)/3).mean()), metrics=metrics)
    s.write(OUT/'comparison.json',report)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__ == '__main__':
    main()
