"""Trace full-gallery ranks and reproduce the diagnosis on fresh places."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_post_b_readout_probe as p

s, d, region = p.s, p.d, p.region
OUT = Path('logs/chapter3_c_post_b_rank_trace_v1')


def trace(features, descriptors):
    q = F.normalize(F.normalize(features, dim=1).flatten(1))
    base = F.normalize(descriptors)
    ab, local = base @ base.T, q @ q.T
    ids = torch.arange(len(q), device=q.device)
    same = ids[:, None]//4 == ids[None, :]//4
    positive = ids[:, None]//4*4 + (ids[:, None]%4 + torch.arange(1, 4, device=q.device))%4
    impostor = ab.masked_fill(same, -torch.inf).argmax(1)

    def ranks(scores):
        negatives = scores.masked_fill(same, -torch.inf).sort(descending=True).values
        return torch.searchsorted(-negatives.contiguous(), -scores.gather(1, positive).contiguous(), right=True) + 1

    first, regional = ranks(ab), ranks(local)
    subset = (first > 1) & (local.gather(1, positive) > local[ids, impostor, None])
    result = dict(trials=first.numel(), baseline_errors=int((first>1).sum()),
                  original_rank=first[subset].tolist(), regional_rank=regional[subset].tolist())
    arrays = dict(base=first.cpu().numpy(), regional=regional.cpu().numpy(), subset=subset.cpu().numpy())
    for weight in (.05, .15):
        rank = ranks((1-weight)*ab + weight*local)
        result[str(weight)] = dict(fixed=int(((first>1)&(rank==1)).sum()),
                                   lost=int(((first==1)&(rank>1)).sum()),
                                   subset_rank=rank[subset].tolist())
        arrays[str(weight)] = rank.cpu().numpy()
    return result, arrays


def fresh_data(places, bank, labels, dataset, args):
    model = s.intervention.build(args, torch.device('cuda')).eval()
    head = region.predictor.load_head().cuda().eval()
    pooled, descriptors = [], []
    for place, (images, _, meta) in zip(places, d.loader(places, dataset, labels)):
        idx = int(place)*4
        torch.testing.assert_close(meta['coordinates'][0], bank['coords'][idx:idx+4], rtol=0, atol=0)
        images = images[0].cuda()
        layers = region.selected_features(model, images)
        last = layers[-1]
        _, _, raw = model.neck(layers)
        pred = head(region.predictor.regional_features(last)).squeeze(-1)
        w = region.predictor.multipliers(last[:, :1], raw.norm(dim=1, keepdim=True).cpu(),
                                         pred.cpu(), list(range(idx, idx+4)))[1]
        feat = (last + s.budget.allocate(last*(1-4e-6), raw, w.cuda())).contiguous()
        z = model.readout(feat)
        if len(pooled)%50 == 0:
            official = region.encode(model, head, images, list(range(idx, idx+4)))[1]
            np.testing.assert_allclose(z.cpu().numpy(), official, rtol=.001, atol=3e-5)
        pooled.append(F.adaptive_avg_pool2d(feat, 2).cpu())
        descriptors.append(z.cpu())
    return torch.cat(pooled), torch.cat(descriptors)


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    data = torch.load(p.m.OUT/'train.pt', weights_only=True)
    x = torch.load(p.OUT/'post_b.pt', weights_only=True)
    held = np.random.default_rng(301).permutation(len(data['places']))[390:]
    rows = (held[:,None]*4 + np.arange(4)).ravel()
    old, arr = trace(x[rows].cuda(), data['target'][rows].cuda())
    assert len(old['original_rank']) == 18
    with np.load(p.OUT/'held_hits.npz') as old_hits:
        np.testing.assert_array_equal(arr['base']==1, old_hits['base'])
        for w in ('0.05','0.15'):
            np.testing.assert_array_equal(arr[w]==1, old_hits['quadrants'+w])
    np.savez_compressed(OUT/'previous.npz', **arr, places=data['places'][held].numpy())
    s.write(OUT/'summary.json', {'previous':old})
    args = s.rules.settings(True)
    bank = torch.load(d.prev.prior.metric.OUT/'training_bank.pt', weights_only=True, mmap=True)
    schedule = s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels = {int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    expanded = torch.load('logs/chapter3_c_mid_expanded_swa_v1/weights.pt', weights_only=True, map_location='cpu')
    pool = sorted(set(labels) - set(data['places'].tolist()) - set(expanded['train'].tolist()))
    assert len(pool) >= 196
    places = np.random.default_rng(908).choice(pool,196,replace=False)
    dataset = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    # The established loader expects tensor-like integer place indices.
    features, descriptors = fresh_data(torch.as_tensor(places),bank,labels,dataset,args)
    fresh, arrays = trace(features.cuda(), descriptors.cuda())
    np.savez_compressed(OUT/'fresh.npz', **arrays, places=places)
    report = dict(previous=old, fresh=fresh)
    s.write(OUT/'summary.json', report)
    print(report,flush=True)


if __name__ == '__main__':
    main()
