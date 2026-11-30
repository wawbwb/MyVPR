"""Full-gallery 280x280 sweep of the frozen Chapter 3 A+B model."""
import fcntl
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from scripts import chapter3_region_predictor_gpu as prior
from scripts.chapter3_region_margin_intervention import build
from scripts.chapter3_warm_residual_rules import settings
from scripts.conv_official_boq import benchmark_datasets, retrieve
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import read, sha, write
from src.official_layer_selection import selected_features

OUT = ROOT / 'logs/chapter3_ab_280_sweep_20261123'
HISTORY = prior.OUT
OFFICIAL = Path('logs/conv_official_boq_v1/baseline')
A_SOURCE = prior.pilot.ARM
B_SOURCE = prior.SOURCE
GRID = prior.predictor.intervention.GRID
BATCH = 8
MICROBATCH = 4
# A is the image-wide L2 budget as a fraction of the original residual.
# B is the extra energy fraction directed to the highest-scoring regions.
CANDIDATES = (
    (.20, .00, 4), (.20, .20, 4),
    (.40, .00, 4), (.40, .20, 4), (.40, .50, 4),
    (.60, .00, 4), (.60, .20, 4),
    (.80, .10, 4), (.80, .50, 4),
    (.40, .20, 8),
)
CONTROL = (.80, .20, 4)
UNIFORM_CONTROL = (.80, .00, 4)


def name(config):
    a, b, k = config
    return f'a{round(100*a):02d}_b{round(100*b):02d}_k{k}'


def residuals(last, residual, scores, configs):
    batch, _, h, w = last.shape
    if h % GRID or w % GRID:
        raise ValueError('The 280 protocol requires 16 equal patch regions')
    order = scores.argsort(dim=1, descending=True, stable=True)
    lengths = residual.norm(dim=1)
    energy = lengths.square()
    share_denom = energy.sum((1, 2)).clamp_min(1e-12)
    weights = []
    for _, fraction, k in configs:
        tiles = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, order[:, :k], True)
        mask = tiles.view(batch, GRID, GRID).repeat_interleave(h//GRID, 1).repeat_interleave(w//GRID, 2)
        share = (energy * mask).sum((1, 2)) / share_denom
        weight = (1 - fraction + (fraction / share.clamp_min(1e-12))[:, None, None] * mask).sqrt()
        weights.append(weight)
    weights = torch.stack(weights)
    cap = prior.pilot.POLICY['patch_cap'] * (last * (1 - 4e-6)).norm(dim=1)
    fractions = last.new_tensor([config[0] for config in configs])
    target = fractions[:, None] * residual.flatten(1).norm(dim=1)
    proposal = lengths * weights
    low = torch.zeros_like(target)
    high = torch.full_like(target, 2.)
    for _ in range(28):
        mid = (low + high) * .5
        length = (proposal * mid[..., None, None]).minimum(cap).flatten(2).norm(dim=-1)
        below = length < target
        low, high = torch.where(below, mid, low), torch.where(below, high, mid)
    multiplier = ((low + high) * .5)[..., None, None] * weights
    factor_cap = cap / lengths.clamp_min(torch.finfo(lengths.dtype).tiny)
    return residual * multiplier.minimum(factor_cap).unsqueeze(2), target, cap


def paired(reference, candidate):
    ref = np.asarray(reference, dtype=bool)
    row = np.asarray(candidate, dtype=bool)
    if ref.shape != row.shape:
        raise ValueError('Mismatched query populations')
    fixed, lost = int((row & ~ref).sum()), int((~row & ref).sum())
    return dict(fixed=fixed, lost=lost, net=fixed-lost, delta_pp=100*(fixed-lost)/len(ref))


@torch.inference_mode()
def model_inputs(model, head, pixels):
    layers = selected_features(model, pixels)
    last = layers[-1]
    _, _, residual = model.neck(layers)
    scores = head(prior.predictor.regional_features(last)).squeeze(-1)
    return last, residual, scores


@torch.inference_mode()
def probe(model, head, datasets):
    for ds in datasets:
        tag = f'{ds.dataset_name}_280'
        ids = [0, 1, 2, 3]
        images = torch.stack([ds[i][0] for i in ids])
        last, residual, scores = model_inputs(model, head, images[:2].cuda())
        control, _, _ = residuals(last, residual, scores, (UNIFORM_CONTROL, CONTROL))
        expected = prior.encode(model, head, images, ids)
        for position, delta in enumerate(control):
            current = model.readout((last+delta).contiguous()).cpu().numpy()
            np.testing.assert_allclose(current, expected[position][:2], atol=2e-6, rtol=1e-4)
        np.testing.assert_allclose(
            model.readout(last.contiguous()).cpu().numpy(),
            model.visual(images[:2].cuda()).cpu().numpy(), atol=2e-6, rtol=1e-4)
        deltas, budgets, caps = residuals(last, residual, scores, CANDIDATES)
        if not bool(torch.isfinite(deltas).all()) or bool((deltas.norm(dim=2) > caps + 1e-6).any()):
            raise ValueError('Probe failed residual cap')
        torch.testing.assert_close(deltas.flatten(2).norm(dim=-1), budgets, atol=1e-6, rtol=1e-4)
        print('PROBE_PASS', tag, flush=True)


def archived_references(ds):
    tag = f'{ds.dataset_name}_280'
    source = HISTORY / tag
    if prior.predictor.retrieval.metadata(ds) != read(source/'contract.json')['benchmark']:
        raise ValueError('Archived A+B population differs')
    run = read(source/'completed.json')
    official = read(OFFICIAL/f'{tag}.json')
    if sha(OFFICIAL/f'{tag}.json') != read(OFFICIAL/'completed.json')['files'][f'{tag}.json']:
        raise ValueError('Archived official result hash differs')
    refs = {'official': official, 'a_unallocated': read(A_SOURCE/f'{tag}.json')}
    for key, arm in [('a_uniform', 'uniform'), ('ab_original', 'predicted')]:
        if sha(source/f'{arm}.json') != run['files'][f'{arm}.json']:
            raise ValueError('Archived A/B result hash differs')
        refs[key] = read(source/f'{arm}.json')
    q = len(ds.ground_truth)
    for row in refs.values():
        if len(row['outcomes']) != q or row['queries'] != q or sum(row['outcomes']) != row['correct']:
            raise ValueError('Archived query counts do not match')
    return refs


@torch.inference_mode()
def evaluate(model, head, ds):
    tag = f'{ds.dataset_name}_280'
    refs = archived_references(ds)
    arrays = {name(c): np.empty((len(ds), 12288), np.float32) for c in CANDIDATES}
    progress = OUT/'progress.json'
    write(progress, dict(phase='encoding', dataset=tag, images=0, total=len(ds)))
    loader = DataLoader(ds, batch_size=BATCH, num_workers=4, pin_memory=True)
    cursor = 0
    max_budget_error = 0.
    max_cap_excess = 0.
    for i, (images, indices) in enumerate(loader):
        if indices.tolist() != list(range(cursor, cursor+len(images))):
            raise ValueError('Unexpected gallery or query order')
        for offset in range(0, len(images), MICROBATCH):
            last, residual, scores = model_inputs(
                model, head, images[offset:offset+MICROBATCH].cuda(non_blocking=True))
            delta, target, cap = residuals(last, residual, scores, CANDIDATES)
            budget_error = ((delta.flatten(2).norm(dim=-1)-target).abs()/target.clamp_min(1e-12)).amax()
            cap_excess = (delta.norm(dim=2)-cap).amax()
            max_budget_error = max(max_budget_error, float(budget_error))
            max_cap_excess = max(max_cap_excess, float(cap_excess))
            if max_budget_error > 1e-4 or max_cap_excess > 1e-6:
                raise ValueError('Full-gallery residual budget/cap failed')
            for k, config in enumerate(CANDIDATES):
                d = model.readout((last+delta[k]).contiguous())
                if not bool(torch.isfinite(d).all()) or float((d.norm(dim=1)-1).abs().max()) > 1e-4:
                    raise ValueError('Invalid descriptor')
                arrays[name(config)][cursor+offset:cursor+offset+len(last)] = d.cpu().numpy()
        cursor += len(images)
        if i % 256 == 0 or cursor == len(ds):
            write(progress, dict(phase='encoding', dataset=tag, images=cursor, total=len(ds)))
            print('ENCODE', tag, cursor, len(ds), flush=True)
    write(progress, dict(phase='full_gallery_search', dataset=tag, images=cursor))
    results = dict(refs)
    for config in CANDIDATES:
        key = name(config)
        results[key] = retrieve(arrays.pop(key), ds)
        results[key]['parameters'] = dict(a_budget_fraction=config[0], b_extra_energy=config[1], b_top_regions=config[2])
        print('EVAL', tag, key, results[key]['correct'], flush=True)
    rows = {}
    for key, value in results.items():
        row = {field: value[field] for field in ('correct', 'queries', 'recall_k', 'recall')}
        if 'parameters' in value:
            row['parameters'] = value['parameters']
        row['vs_official'] = paired(refs['official']['outcomes'], value['outcomes'])
        row['vs_ab_original'] = paired(refs['ab_original']['outcomes'], value['outcomes'])
        rows[key] = row
    hits = OUT/f'{tag}_r1.tmp.npz'
    np.savez_compressed(hits, **{key: np.asarray(value['outcomes'], bool) for key, value in results.items()})
    hits.replace(OUT/f'{tag}_r1.npz')
    report = dict(results=rows, max_budget_relative_error=max_budget_error, max_patch_cap_excess=max_cap_excess)
    write(OUT/f'{tag}.json', report)
    return report


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != prior.pilot.GPU:
        raise ValueError('Expected the project GPU UUID')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as shared:
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if torch.cuda.mem_get_info()[0] < 5*1024**3:
            raise RuntimeError('Insufficient GPU headroom')
        memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(4*1024**3 / memory)
        datasets = benchmark_datasets(280)
        if sha(B_SOURCE/'head.pt') != read(B_SOURCE/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('B head checksum differs')
        contract = dict(input_size=280, candidates=[list(c) for c in CANDIDATES],
            official=sha(OFFICIAL/'completed.json'), a=sha(A_SOURCE/'last.pt'), b=sha(B_SOURCE/'head.pt'),
            historical_ab=sha(HISTORY/'completed.json'), source=sha(Path(__file__)),
            benchmark={ds.dataset_name: prior.predictor.retrieval.metadata(ds) for ds in datasets},
            torch=str(torch.__version__), precision='FP32')
        open_contract(OUT, contract, True)
        for dataset in datasets:
            archived_references(dataset)
        model = build(settings(True), torch.device('cuda'))
        head = prior.predictor.load_head().cuda()
        probe(model, head, datasets)
        reports = {}
        for dataset in datasets:
            tag = f'{dataset.dataset_name}_280'
            report = OUT/f'{tag}.json'
            reports[tag] = read(report) if report.exists() else evaluate(model, head, dataset)
        dual_gain = [name(c) for c in CANDIDATES if all(
            row['results'][name(c)]['vs_official']['net'] > 0 for row in reports.values())]
        write(OUT/'summary.json', dict(contract=contract, reports=reports, dual_gain=dual_gain,
              scope='Exploratory selection on exposed validation datasets; no test-set claims'))
        write(OUT/'progress.json', dict(phase='complete', dual_gain=dual_gain))
        print('COMPLETE', dual_gain, flush=True)


if __name__ == '__main__':
    main()
