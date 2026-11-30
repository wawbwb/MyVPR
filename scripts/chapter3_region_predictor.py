"""Fit a single-image regional head and evaluate its equal-budget retrieval arms."""

import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_region_budget_pilot as pilot
from scripts import chapter3_region_distinctiveness as distinctiveness
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_region_soft_allocation as soft
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import MatchedPlaces, code_hash, read, seal, sha, verify, write
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features

OUT = Path('logs/chapter3_region_predictor_v2')
ARMS = ('uniform', 'predicted', 'shuffled')
SIZES = (322, 280)
TRAIN_CANDIDATES = 96
TRAIN_STEPS = 1024


def design(data, cache, diagnostic_reference, distinct_reference):
    diagnostic = set(map(int, diagnostic_reference['plan']))
    excluded = set(distinct_reference['positions'])
    excluded.update(j for row in diagnostic_reference['plan'].values() for j in row)
    choices = np.asarray([i for i in range(len(cache['train_indices'])) if i not in excluded])
    candidates = np.random.default_rng(43).choice(choices, TRAIN_CANDIDATES, replace=False).tolist()
    plan = distinctiveness.local_plan(data, cache['train_indices'],
                                     dict(training=candidates, reserved=sorted(excluded)))['training']
    if len(plan) < 48 or set(map(int, plan)).intersection(diagnostic):
        raise ValueError('Insufficient disjoint training locations for the prediction head')
    return plan


def load_head():
    head = nn.Sequential(nn.Linear(768, 32), nn.GELU(), nn.Linear(32, 1))
    path = OUT/'head.pt'
    if path.exists():
        head.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return head.eval()


def central_tiles(tensor):
    # A 23x23 grid leaves a neutral perimeter. All 16 selectable tiles
    # have the same number of patches, including in the shuffle control.
    y, x = [(size % intervention.GRID) // 2 for size in tensor.shape[-2:]]
    h, w = [(size // intervention.GRID) * intervention.GRID for size in tensor.shape[-2:]]
    return y, x, h, w


def regional_features(last):
    y, x, h, w = central_tiles(last)
    crop = last[..., y:y+h, x:x+w]
    tiles = F.adaptive_avg_pool2d(crop, intervention.GRID)
    tiles = tiles - tiles.mean(dim=(2, 3), keepdim=True)
    return F.normalize(tiles.flatten(2).transpose(1, 2), dim=-1)


@torch.inference_mode()
def make_training_data(model, places, plan):
    cache = OUT/'training_data.pt'
    if cache.exists():
        provenance = read(OUT/'training_data.json')
        if provenance != dict(sha256=sha(cache), contract=sha(OUT/'contract.json')):
            raise ValueError('Training feature cache identity changed')
        return torch.load(cache, map_location='cpu', weights_only=True)
    intervention.OUT = OUT
    gallery, features, coords = intervention.collect(model, places, plan, 'cpu')
    rows = intervention.intervene(model, plan, gallery, features, coords, 'cpu')
    inputs = torch.cat([regional_features(features[r['place']][0][r['view']:r['view']+1])
                        for r in rows])
    raw = torch.tensor([r['margins'] for r in rows])[:, :, 2:].mean(dim=1)
    raw = raw - raw.mean(dim=1, keepdim=True)
    target = raw / raw.std(dim=1, keepdim=True).clamp_min(1e-5)
    value = dict(inputs=inputs, target=target, locations=len(plan))
    tmp = cache.with_name(cache.name + '.tmp')
    torch.save(value, tmp)
    write(OUT/'training_margins.json', rows)
    write(OUT/'training_data.json', dict(sha256=sha(tmp), contract=sha(OUT/'contract.json')))
    tmp.replace(cache)
    return value


def fit(model, places, plan):
    data = make_training_data(model, places, plan)
    torch.manual_seed(43)
    head = load_head()
    if (OUT/'head.pt').exists():
        summary = read(OUT/'training_summary.json')
        if summary['checkpoint_sha256'] != sha(OUT/'head.pt'):
            raise ValueError('Prediction head checkpoint changed')
        return head
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    head.train()
    rng = torch.Generator().manual_seed(43)
    # Newly extracted tensors were created under inference_mode.
    inputs, target = data['inputs'].clone(), data['target'].clone()
    losses = []
    for step in range(1, TRAIN_STEPS+1):
        batch = torch.randint(len(inputs), (32,), generator=rng)
        score = head(inputs[batch]).squeeze(-1)
        loss = F.mse_loss(score - score.mean(dim=1, keepdim=True), target[batch])
        if not bool(loss.isfinite()):
            raise ValueError('Nonfinite region-head loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 128 == 0:
            write(OUT/'progress.json', dict(phase='predictor_training', step=step, total=TRAIN_STEPS))
    checkpoint = OUT/'head.pt'
    temporary = checkpoint.with_suffix('.tmp')
    torch.save(head.state_dict(), temporary)
    record = dict(steps=TRAIN_STEPS, training_locations=data['locations'], queries=len(inputs),
                  first128=float(np.mean(losses[:128])), last128=float(np.mean(losses[-128:])),
                  checkpoint_sha256=sha(temporary))
    write(OUT/'training_summary.json', record)
    temporary.replace(checkpoint)
    print('TRAINED',record,flush=True)
    return head.eval()


def multipliers(last, residual, scores, indices):
    y, x, h, w = central_tiles(last)
    grid = intervention.GRID
    top = scores.argsort(descending=True, stable=True)[:, :soft.TOP_K]
    hits = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, top, True)
    selected = hits.view(-1, grid, grid).repeat_interleave(h//grid, 1).repeat_interleave(w//grid, 2)
    patch_energy = residual.square().sum(dim=1)
    share = (patch_energy[:, y:y+h, x:x+w] * selected).sum((1, 2)) / patch_energy.sum((1, 2)).clamp_min(1e-12)
    base = 1 - soft.EXTRA_ENERGY_FRACTION
    # Keep the perimeter at the common base weight and shuffle only equal-sized tiles.
    values = (base + hits * (soft.EXTRA_ENERGY_FRACTION/share.clamp_min(1e-12))[:, None]).sqrt()
    orders = torch.stack([torch.randperm(grid**2, generator=torch.Generator().manual_seed(43+i))
                          for i in indices])
    results = []
    for weights in (values, values.gather(1, orders)):
        region = weights.view(-1, grid, grid).repeat_interleave(h//grid, 1).repeat_interleave(w//grid, 2)
        results.append(F.pad(region, (x, last.shape[-1]-x-w, y, last.shape[-2]-y-h), value=base**.5))
    return torch.ones_like(results[0]), *results


@torch.inference_mode()
def encode_batch(model, head, images, indices):
    layers = selected_features(model, images)
    last = layers[-1]
    _, _, residual = model.neck(layers)
    scores = head(regional_features(last)).squeeze(-1)
    weights = multipliers(last, residual, scores, indices)
    target = .8 * residual.flatten(1).norm(dim=1)
    descriptors = []
    for control in weights:
        delta = pilot.allocate(last * (1 - 4e-6), residual, control)
        budget_error = ((delta.flatten(1).norm(dim=1) - target).abs() / target.clamp_min(1e-12)).max()
        cap_error = (delta.norm(dim=1) - pilot.POLICY['patch_cap'] * last.norm(dim=1)).max()
        if not bool(torch.isfinite(delta).all()) or budget_error > 1e-4 or cap_error > 1e-6:
            raise ValueError(f'Equal-budget check failed: {budget_error}, {cap_error}')
        descriptors.append(model.readout((last+delta).contiguous()).numpy())
    return descriptors


def store_shard(folders, arrays, start):
    for arm, array in zip(ARMS, arrays):
        retrieval.validate_array(array, len(array))
        data, marker = retrieval.paths(folders[arm], start)
        tmp = data.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.save(stream, array, allow_pickle=False)
        tmp.replace(data)
        write(marker, dict(start=start, count=len(array), sha256=sha(data)))


def run_benchmark(model, head, dataset, size):
    tag = f'{dataset.dataset_name}_{size}'
    directory = OUT/tag
    open_contract(directory, dict(benchmark=retrieval.metadata(dataset), size=size,
        head=sha(OUT/'head.pt'), run=sha(OUT/'contract.json')), True)
    if (directory/'completed.json').exists():
        verify(directory)
        return read(directory/'comparison.json')
    folders = {arm: directory/arm for arm in ARMS}
    for folder in folders.values():
        folder.mkdir(exist_ok=True)
    cursors = [retrieval.load_shards(folder, len(dataset)) for folder in folders.values()]
    cursor = min(cursors)
    loader = DataLoader(Subset(dataset, range(cursor, len(dataset))), batch_size=4, num_workers=4)
    parts, start = [], cursor
    for images, indices in loader:
        expected = list(range(cursor, cursor+len(images)))
        if indices.tolist() != expected:
            raise ValueError('Benchmark order changed')
        parts.append(encode_batch(model, head, images, expected))
        cursor += len(images)
        if cursor-start == retrieval.SHARD or cursor == len(dataset):
            store_shard(folders, [np.concatenate(chunks) for chunks in zip(*parts)], start)
            write(OUT/'progress.json', dict(phase='full_gallery_encoding', dataset=tag,
                                            images=cursor, total=len(dataset)))
            print('ENCODE',tag,cursor,len(dataset),flush=True)
            parts, start = [], cursor
    metrics = {}
    for arm, folder in folders.items():
        feature = np.empty((len(dataset), 12288), dtype=np.float32)
        if retrieval.load_shards(folder, len(dataset), feature) != len(dataset):
            raise ValueError('Incomplete benchmark descriptors')
        write(OUT/'progress.json', dict(phase='full_gallery_search', dataset=tag, arm=arm))
        metrics[arm] = retrieval.cpu_retrieve(feature, dataset.num_references, dataset.ground_truth)
        del feature
        write(directory/f'{arm}.json', metrics[arm])
    result = dict(counts={arm: row['correct'] for arm, row in metrics.items()},
                  queries=metrics['uniform']['queries'],
                  recall={arm: row['recall'] for arm, row in metrics.items()},
                  predicted_vs={arm: exact_paired(metrics[arm]['outcomes'], metrics['predicted']['outcomes'])
                                for arm in ('uniform', 'shuffled')})
    write(directory/'comparison.json', result)
    seal(directory)
    print('EVAL',tag,result['counts'],flush=True)
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(8)
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        diagnostic_path = intervention.OUT
        diagnostic_reference = verify(diagnostic_path)
        distinct_reference = verify(intervention.REFERENCE)
        verify(soft.OUT)
        args = rules.settings(True)
        data, cache, _ = rules.context(args)
        plan = design(data, cache, diagnostic_reference, distinct_reference)
        open_contract(OUT, dict(code=code_hash(Path(__file__)), a1=sha(pilot.ARM/'completed.json'),
            diagnostic=sha(diagnostic_path/'completed.json'), soft=sha(soft.OUT/'completed.json'),
            sources={str(Path(m.__file__).relative_to(ROOT)): code_hash(Path(m.__file__))
                     for m in (intervention, soft, pilot, retrieval, distinctiveness)},
            training_plan=plan, training_steps=TRAIN_STEPS, fit_seed=43,
            benchmark_order=list(SIZES), arms=list(ARMS), device='cpu'), args.resume)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json', dict(phase='loading_frozen_checkpoint', training_places=len(plan)))
        model = intervention.build(args, 'cpu')
        places = MatchedPlaces(data, cache['train_indices'], 99)
        head = fit(model, places, {int(k): v for k, v in plan.items()})
        probe = places[int(next(iter(plan)))][0][:2]
        for size in SIZES:
            images = F.interpolate(probe, (size, size), mode='bicubic', align_corners=False,
                                   antialias=True)
            for descriptors in encode_batch(model, head, images, [0, 1]):
                retrieval.validate_array(descriptors, len(images))
        print('Both resolutions passed descriptor and equal-budget checks', flush=True)
        comparison = {}
        for size in SIZES:
            for bench in retrieval.benchmark_datasets(size):
                comparison[f'{bench.dataset_name}_{size}'] = run_benchmark(model, head, bench, size)
        write(OUT/'comparison.json', comparison)
        write(OUT/'progress.json', dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
