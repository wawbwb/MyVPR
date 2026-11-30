"""Ablate whether regional B can constrain and allocate unsaturated A residuals."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_adaptive_impostors_public as evaluation
from scripts import chapter3_c_query_region_public as public
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches
from scripts.train_slgd import code_hash, read, sha, write

OUT = Path('logs/chapter3_b_independent_clamp_v1')
ARMS = ('a_bounded', 'ab_current', 'a_unbounded', 'matched_uniform', 'matched_predicted',
        'gsv_uniform', 'gsv_predicted', 'gsv_predicted_080', 'gsv_predicted_120')
SCALES = (.8, 1., 1.2)
CALIBRATION_BATCHES = 8
CAP = .025
FRACTION = .8
DATASETS = {'pitts-val': (False, False), 'msls-val': (False, True), 'pitts-test': (True, False)}


def norm(tensor):
    return tensor.flatten(1).norm(dim=1)


def allocate(residual, weights, cap, requested):
    """Match the requested image budget up to the feasible patch capacity."""
    lengths = residual.norm(dim=1)
    proposal = lengths * weights
    active = proposal > 1e-12
    capacity = cap * active
    target = requested.minimum(norm(capacity))
    # The largest saturation breakpoint is a valid upper bracket for every image.
    upper = (capacity / proposal.clamp_min(1e-12)).flatten(1).amax(dim=1)
    lower = torch.zeros_like(upper)
    for _ in range(36):
        mid = .5 * (lower + upper)
        size = norm((proposal * mid[:, None, None]).minimum(capacity))
        small = size < target
        lower, upper = torch.where(small, mid, lower), torch.where(small, upper, mid)
    final_size = (proposal * (.5 * (lower + upper))[:, None, None]).minimum(capacity)
    direction = residual / lengths.clamp_min(1e-12)[:, None]
    return direction * final_size[:, None], target


def targets(model, images):
    last = public.region.selected_features(model, images.cuda())[-1]
    anchor, _, bounded = model.neck((last, last, last))
    # Removing tanh preserves the scale at the origin while removing the cap.
    unsaturated = CAP * last.square().mean(dim=1, keepdim=True).sqrt() * model.neck.last_raw
    return last, anchor, bounded, unsaturated


def calibrate(model, args):
    path = OUT / 'calibration.json'
    if path.exists():
        return read(path)
    s = public.s
    data, cache, source = s.rules.context(args)
    schedule = source['config']['schedule'][:CALIBRATION_BATCHES]
    batcher = DataLoader(PlaceBatches(data, cache['train_indices'], schedule),
                         batch_size=None, num_workers=2)
    ratios = []
    for images, *_ in batcher:
        for batch in images.split(2):
            last, _, bounded, _ = targets(model, batch)
            ratios.append((FRACTION * norm(bounded) / norm(last).clamp_min(1e-12)).cpu())
    values = torch.cat(ratios)
    calibration = dict(images=values.numel(), ratio=float(values.mean()),
                       observed_quantiles=values.quantile(torch.tensor([.1, .5, .9])).tolist(),
                       strength_scalers=list(SCALES), schedule=schedule)
    assert 0 < calibration['ratio'] < CAP
    write(path, calibration)
    return calibration


def scores(hits, reference):
    return dict(correct=hits.sum(0).tolist(), gained=(hits & ~reference).sum(0).tolist(),
                lost=(~hits & reference).sum(0).tolist())


def evaluate(model, predictor, choice, tau):
    s, region = public.s, public.region
    data, tag, archived_ab, q, g, truth, archived_hits, *_ = next(evaluation.benchmark(*DATASETS[choice]))
    summary = OUT / f'{tag}.json'
    if summary.is_file():
        return
    bank = {name: np.empty_like(archived_ab) for name in ARMS}
    count = 0
    stats = torch.zeros((len(ARMS), 4), device='cuda', dtype=torch.float64)
    worst_budget_error = torch.zeros((), device='cuda')
    worst_cap_excess = torch.zeros((), device='cuda')
    impossible_old_budget = torch.zeros((), device='cuda', dtype=torch.int64)
    for step, (images, ids) in enumerate(DataLoader(data, batch_size=2, num_workers=4), 1):
        last, a, bounded, raw = targets(model, images)
        logits = predictor(region.predictor.regional_features(last)).squeeze(-1)
        weights = [region.predictor.multipliers(last[:, :1], r.norm(dim=1, keepdim=True).cpu(),
                                                logits.cpu(), ids.tolist())[:2] for r in (bounded, raw)]
        original = s.budget.allocate(last * (1 - 4e-6), bounded, weights[0][1].cuda())
        uniform, predicted = [w.cuda() for w in weights[1]]
        patch_cap = CAP * last.norm(dim=1)
        feature_norm = norm(last).clamp_min(1e-12)
        matched = norm(original)
        calibrated = tau * feature_norm
        requested = (matched, matched, calibrated, calibrated, SCALES[0] * calibrated, SCALES[2] * calibrated)
        pairs = [allocate(raw, w, patch_cap, target) for w, target in
                 zip((uniform, predicted, uniform, predicted, predicted, predicted), requested)]
        impossible_old_budget += (.8 * norm(raw) > norm(patch_cap * (raw.norm(dim=1) > 1e-12))).sum()
        residuals = (bounded, original, raw, *(delta for delta, _ in pairs))
        for i, (name, residual) in enumerate(zip(ARMS, residuals)):
            norms = norm(residual)
            patch = residual.norm(dim=1)
            stats[i, 0] += (norms / feature_norm).sum(dtype=torch.float64)
            stats[i, 1] += (patch > patch_cap + 1e-5).flatten(1).float().mean(1).sum(dtype=torch.float64)
            stats[i, 2] += ((patch >= .999 * patch_cap) & (patch_cap > 1e-9)).flatten(1).float().mean(1).sum(dtype=torch.float64)
            if i >= 3:
                target = pairs[i-3][1]
                stats[i, 3] += ((requested[i-3] - target) > 1e-5).sum()
                worst_budget_error = torch.maximum(worst_budget_error,
                    ((norms - target).abs() / target.clamp_min(1e-6)).max())
                worst_cap_excess = torch.maximum(worst_cap_excess, (patch - patch_cap).max())
            desc = model.readout((a if name == 'a_bounded' else last + residual).contiguous())
            bank[name][ids.numpy()] = desc.cpu().numpy()
        if step == 1 or step % 1000 == 0:
            np.testing.assert_allclose(bank['ab_current'][ids.numpy()], archived_ab[ids.numpy()], rtol=.001, atol=3e-5)
            print(tag, 'encoded', count + len(ids), '/', len(data), flush=True)
        count += len(ids)

    assert count == len(data)
    maximum_budget_error, maximum_cap_excess = float(worst_budget_error), float(worst_cap_excess)
    if maximum_budget_error > 1e-4 or maximum_cap_excess > 3e-6:
        raise ValueError(f'Allocation check failed: budget error {maximum_budget_error}, cap {maximum_cap_excess}')
    hits = {name: evaluation.compact_evaluate(desc[g], desc[q], truth)[1] for name, desc in bank.items()}
    np.testing.assert_array_equal(hits['ab_current'], archived_hits)
    np.savez_compressed(OUT / f'{tag}_hits.npz', **hits)
    diagnostics = {name: dict(zip(('relative_residual_norm', 'fraction_over_patch_cap',
                                   'fraction_at_patch_cap', 'images_with_reduced_budget'), row))
                   for name, row in zip(ARMS, (stats / count).cpu().tolist())}
    for item in diagnostics.values():
        item['images_with_reduced_budget'] = round(item['images_with_reduced_budget'] * count)
    references = {'ab_current': 'a_bounded', 'matched_uniform': 'ab_current',
                  'matched_predicted': 'matched_uniform', 'gsv_predicted': 'gsv_uniform',
                  'gsv_predicted_080': 'gsv_predicted', 'gsv_predicted_120': 'gsv_predicted'}
    report = dict(dataset=tag, queries=len(q), references=len(g), images=count,
                  measures=['R@1', 'R@10'], budget_max_relative_error=maximum_budget_error,
                  patch_cap_max_excess=maximum_cap_excess,
                  images_with_infeasible_original_b_rule=int(impossible_old_budget), diagnostics=diagnostics,
                  vs_a_bounded={name: scores(arm_hits, hits['a_bounded']) for name, arm_hits in hits.items()},
                  vs_ab_current={name: scores(arm_hits, hits['ab_current']) for name, arm_hits in hits.items()},
                  direct_comparisons={name: dict(reference=ref, **scores(hits[name], hits[ref]))
                                      for name, ref in references.items()})
    write(summary, report)
    print(tag, report['vs_ab_current'], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', nargs='*', choices=tuple(DATASETS))
    cli = parser.parse_args()
    os.chdir(ROOT)
    s, region = public.s, public.region
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 2200 * 1024**2:
        raise RuntimeError('Expected at least 2200 MiB free on the experiment GPU')
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lock_path = OUT.parent / f'{OUT.name}.lock'
    args = s.rules.settings(True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = (s.budget.ARM / 'last.pt', region.predictor.OUT / 'head.pt')
        open_contract(OUT, dict(source_code=code_hash(Path(__file__)), arms=list(ARMS),
                                files={str(path): sha(path) for path in paths}), resume=True)
        model = s.intervention.build(args, torch.device('cuda'))
        predictor = region.predictor.load_head().cuda().eval()
        cal = calibrate(model, args)
        print('GSV calibration:', {k: cal[k] for k in ('images', 'ratio', 'observed_quantiles')}, flush=True)
        for choice in (cli.dataset or DATASETS):
            evaluate(model, predictor, choice, cal['ratio'])


if __name__ == '__main__':
    main()
