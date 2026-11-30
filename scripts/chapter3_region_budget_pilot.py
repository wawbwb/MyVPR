"""Audit cross-view pseudo-correspondences and equal residual budgets on GSV."""

import argparse
import fcntl
from itertools import combinations
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts import conditional_complement as complement
from scripts import chapter3_warm_residual_rules as rules
from scripts.chapter3_warm_matched_linear import GPU
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import MatchedPlaces, code_hash, parameter_hash, read, seal, sha, verify, write
from src.slgd_hard_protocol import distance_metres

OUT = Path('logs/chapter3_region_budget_pilot_v1')
ARM = Path('logs/conditional_complement_v1/train_b_last_condition')
POLICY = dict(seed=42, places_per_split=32, views_per_place=4, safe_distance_m=25,
              negative_quantile=.99, min_margin=.02, patch_cap=.025,
              budget_fraction=.8, relative_tolerance=1e-4)


def allocate(last, residual, weights):
    """Preserve patch directions, solve one capped per-image budget by bisection."""
    lengths = residual.norm(dim=1)
    cap = POLICY['patch_cap'] * last.norm(dim=1)
    target = POLICY['budget_fraction'] * lengths.flatten(1).norm(dim=1)
    proposal = lengths * weights
    lo = torch.zeros_like(target)
    # All historical lengths are already capped. With weights >= .5, 2 is feasible.
    hi = torch.full_like(target, 2.)
    for _ in range(28):
        mid = (lo + hi) / 2
        actual = (proposal * mid[:, None, None]).minimum(cap).flatten(1).norm(dim=1)
        below = actual < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    multiplier = ((lo + hi) / 2)[:, None, None] * weights
    factor_cap = cap / lengths.clamp_min(torch.finfo(lengths.dtype).tiny)
    return residual * multiplier.minimum(factor_cap)[:, None]


def check_allocations(last, residual, weights):
    if not bool(torch.isfinite(weights).all() and (weights >= .5).all()):
        raise ValueError('Allocation weights must be finite and at least .5')
    result = allocate(last, residual, weights)
    target = POLICY['budget_fraction'] * residual.flatten(1).norm(dim=1)
    actual = result.flatten(1).norm(dim=1)
    error = ((actual - target).abs() / target.clamp_min(1e-12)).max()
    excess = (result.norm(dim=1) - POLICY['patch_cap'] * last.norm(dim=1)).max()
    if not bool(torch.isfinite(result).all()) or error > POLICY['relative_tolerance'] or excess > 1e-6:
        raise ValueError(f'Residual budget violated: relative error {error}, cap excess {excess}')
    return result, float(error)


def smoke():
    gen = torch.Generator().manual_seed(42)
    last = torch.randn(3, 16, 5, 7, generator=gen)
    residual = .025 * last
    residual[0].zero_()
    weights = .5 + torch.rand(residual.shape[:1] + residual.shape[2:], generator=gen)
    uniform, _ = check_allocations(last, residual, torch.ones_like(weights))
    varied, _ = check_allocations(last, residual, weights)
    torch.testing.assert_close(uniform, .8 * residual)
    assert not bool(varied[0].any()) and not torch.allclose(varied[1:], uniform[1:])


def correspondences(left, right):
    similarities = left @ right.T
    a, ia = similarities.topk(2, dim=1)
    b, ib = similarities.T.topk(2, dim=1)
    index = torch.arange(len(left), device=left.device)
    partner = ia[:, 0]
    margin = (a[:, 0] - a[:, 1]).minimum((b[:, 0] - b[:, 1])[partner])
    keep = (ib[partner, 0] == index) & (margin >= POLICY['min_margin'])
    return torch.stack((index[keep], partner[keep], a[keep, 0], margin[keep]), dim=1).cpu()


def pairs(bank, coordinates):
    size = len(bank)
    coords = np.asarray(coordinates).reshape(-1, 2)
    distances = distance_metres(coords, coords).reshape(size, 4, size, 4).min(axis=(1, 3))
    distances[distances < POLICY['safe_distance_m']] = np.inf
    if not np.isfinite(distances).any(axis=1).all():
        raise ValueError('No GPS-safe negative for a sampled place')
    positive, negative = [], []
    for i, views in enumerate(bank):
        j = int(distances[i].argmin())
        local = views.cuda()
        other = bank[j].cuda()
        for a, b in combinations(range(4), 2):
            positive.append((i, a, i, b, correspondences(local[a], local[b])))
            negative.append((i, a, j, b, correspondences(local[a], other[b])))
    return positive, negative


def summarize(records, threshold, patch_count):
    matches = [int((r[-1][:, 2] >= threshold).sum()) for r in records]
    return dict(pairs=len(matches), mean_matches=float(np.mean(matches)),
                median_matches=float(np.median(matches)), patch_coverage=float(np.mean(matches)/patch_count),
                pairs_at_least_5=int(np.count_nonzero(np.asarray(matches) >= 5)))


@torch.inference_mode()
def extract(model, places, indices, phase):
    tokens, coords, image_hashes, errors, changed = [], [], [], [], []
    generator = torch.Generator(device='cuda').manual_seed(POLICY['seed'])
    loader = DataLoader(Subset(places, indices), batch_size=None, num_workers=4)
    for i, (images, _, meta) in enumerate(loader):
        features = model.features(images.cuda())
        last = features[-1]
        _, _, residual = model.neck(features, auxiliary=False)
        # Synthetic scores exercise the solver before training a reliability head.
        weights = .5 + torch.rand(residual.shape[0], *residual.shape[2:], device='cuda', generator=generator)
        perm = torch.randperm(weights[0].numel(), device='cuda', generator=generator)
        variants = (torch.ones_like(weights), weights, weights.flatten(1)[:, perm].reshape_as(weights))
        outputs = []
        for variant in variants:
            value, err = check_allocations(last, residual, variant)
            outputs.append(value)
            errors.append(err)
        changed.append(float((outputs[1] - outputs[2]).flatten(1).norm(dim=1).mean()))
        pool = POLICY.get('region_pool')
        if pool:
            local = F.avg_pool2d(last, pool)
            local = local - local.mean(dim=(2, 3), keepdim=True)
        else:
            local = last
        tokens.append(F.normalize(local.flatten(2).transpose(1, 2), dim=-1).cpu())
        coords.append(meta['coordinates'].tolist())
        if (images[:, None] == images[None, :]).flatten(2).all(dim=2).triu(1).any():
            image_hashes.append(i)
        if (i + 1) % 4 == 0:
            write(OUT / 'progress.json', dict(phase=phase, places=i+1, total=len(indices)))
    return tokens, coords, dict(max_relative_budget_error=max(errors),
        mean_tensor_change_after_permutation=float(np.mean(changed)),
        places_with_pixel_identical_views=image_hashes)


def run(resume):
    args = rules.settings(resume)
    args.stage, args.arm, args.warm_start = 'train', 'b_last_condition', rules.WARM
    archived = verify(ARM)
    contract, data, cache = complement.study_contract(args)
    for key, value in contract.items():
        if archived.get(key) != value:
            raise ValueError(f'A1 archived contract differs: {key}')
    places = MatchedPlaces(data, cache['train_indices'], 99)
    rng = np.random.default_rng(POLICY['seed'])
    n = POLICY['places_per_split']
    selected = rng.choice(len(cache['train_indices']), 2*n, replace=False).tolist()
    open_contract(OUT, dict(policy=POLICY, a1=sha(ARM/'completed.json'),
        code=code_hash(Path(__file__)), positions=selected,
        place_ids=[archived['train_places'][i] for i in selected]), resume)
    if (OUT/'completed.json').exists():
        verify(OUT)
        return
    write(OUT/'progress.json', dict(phase='restoring_a1'))
    model, _, _ = complement.make_model(args, places[selected[0]][0])
    state = complement.load_parameters(model, ARM/'last.pt')
    if (state['contract_sha256'] != sha(ARM/'contract.json')
            or parameter_hash(model) != read(ARM/'summary.json')['final_parameter_sha256']):
        raise ValueError('Wrong trained A1 weights')
    model.eval().requires_grad_(False)
    rows = {}
    for phase, indices in (('calibration', selected[:n]), ('diagnostic', selected[n:])):
        bank, coords, budget = extract(model, places, indices, phase)
        if budget['places_with_pixel_identical_views']:
            raise ValueError(f'Unexpected duplicate photographs in {phase}')
        positive, negative = pairs(bank, coords)
        patch_count = bank[0].shape[1]
        if phase == 'calibration':
            null = torch.cat([r[-1][:, 2] for r in negative])
            if len(null) < 100:
                raise ValueError('Insufficient GPS-safe null matches')
            if 'null_coverage' in POLICY:
                count = max(1, int(len(negative) * patch_count * POLICY['null_coverage']))
                threshold = float(null.topk(min(count, len(null))).values[-1])
            else:
                threshold = float(null.quantile(POLICY['negative_quantile']))
        rows[phase] = dict(budget=budget, positives=summarize(positive, threshold, patch_count),
                           negatives=summarize(negative, threshold, patch_count))
        write(OUT/f'{phase}_correspondences.json', [
            dict(left_place=indices[i], left_view=a, right_place=indices[j], right_view=b,
                 same_place=same, matches=r[r[:, 2] >= threshold].tolist())
            for same, records in ((True, positive), (False, negative))
            for i, a, j, b, r in records])
        print(phase, rows[phase], flush=True)
    write(OUT/'summary.json', dict(threshold=threshold, rows=rows, manual_audit_pending=True))
    write(OUT/'progress.json', dict(phase='complete'))
    seal(OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--regional', action='store_true')
    opts = parser.parse_args()
    smoke()
    if not opts.smoke:
        if opts.regional:
            POLICY.update(region_pool=2, null_coverage=.02)
            OUT = Path('logs/chapter3_region_budget_pilot_regional_v1')
        os.chdir(ROOT)
        if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU or torch.cuda.device_count() != 1:
            raise ValueError('Expected the existing physical GPU as the only visible CUDA device')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.50, 0)
        with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print('GPU ready; checking A1 and the historical GSV manifest', flush=True)
            run(opts.resume)
