"""Run equal-budget regional interventions and a disjoint-reference transfer test."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_region_budget_pilot as pilot
from scripts import conditional_complement as complement
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import tensor_hash
from scripts.train_slgd import MatchedPlaces, code_hash, parameter_hash, read, seal, sha, verify, write
from src.conditional_complement_protocol import POLICY as A_POLICY
from src.models.conditional_complement import AnchoredConditionalNeck
from src.models.official_boq import build_adapter, load_official
from src.official_layer_selection import selected_features
from src.official_transfer_diagnosis import ScaledRMSNeck
from src.slgd_hard_protocol import distance_metres

OUT = Path('logs/chapter3_region_margin_intervention_v1')
REFERENCE = Path('logs/chapter3_region_distinctiveness_local_v1')
GRID = 4
FRACTION = .8
ANCHOR_VIEWS = (0, 2)


def build(args, device):
    visual = load_official(args.official_cache, args.dino_source, device)
    if tensor_hash(visual) != read(args.reference/'baseline/summary.json')['frozen_tensor_sha256']:
        raise ValueError('Official encoder/readout weights differ')
    model = build_adapter(visual, A_POLICY['seed']).to(device)
    model.fusion_layers = (12, 12, 12)
    anchor = ScaledRMSNeck(model.neck, A_POLICY['rho'])
    model.neck = AnchoredConditionalNeck(anchor, 'b_last_condition', dim=A_POLICY['dim'],
                                        rank=A_POLICY['rank']).to(device)
    state = complement.load_parameters(model, pilot.ARM/'last.pt')
    if (state['contract_sha256'] != sha(pilot.ARM/'contract.json')
            or parameter_hash(model) != read(pilot.ARM/'summary.json')['final_parameter_sha256']):
        raise ValueError('Unexpected A1 parameters')
    return model.eval().requires_grad_(False)


def make_interventions(last, residual):
    h, w = last.shape[-2:]
    if h % GRID or w % GRID:
        raise ValueError('Grid must divide the native GSV patch lattice')
    row = torch.arange(h, device=last.device) // (h // GRID)
    col = torch.arange(w, device=last.device) // (w // GRID)
    grid = row[:, None] * GRID + col
    mask = grid[None] == torch.arange(GRID**2, device=last.device)[:, None, None]
    tiles = residual[None] * mask[:, None]
    norms = tiles.flatten(1).norm(dim=1)
    budget = FRACTION * norms.min()
    if not bool(torch.isfinite(budget)) or budget <= 0:
        raise ValueError('Regional budget must be finite, positive, and feasible in every region')
    uniform = (budget / residual.norm()) * residual
    regional = (budget / norms)[:, None, None, None] * tiles
    delta = torch.cat((uniform[None], regional))
    error = (delta.flatten(1).norm(dim=1) / budget - 1).abs().max()
    cap_excess = (delta.norm(dim=1) - A_POLICY['rho'] * last.norm(dim=0)).max()
    if error > 1e-4 or cap_excess > 1e-6:
        raise ValueError('Unmatched intervention norm or patch cap violation')
    return torch.cat((last[None], last[None] + delta)), norms, budget / last.norm(), float(error)


def run_smoke():
    last = torch.ones(8, 20, 20)
    residual = last * .02
    values, norms, relative, error = make_interventions(last, residual)
    assert values.shape == (18, 8, 20, 20) and torch.all(norms == norms[0])
    assert 0 < relative < .025 and error < 1e-5


@torch.inference_mode()
def collect(model, places, plan, device):
    indices = list(dict.fromkeys([*plan, *(j for row in plan.values() for j in row)]))
    gallery, anchor_features, coords = {}, {}, {}
    loader = DataLoader(Subset(places, indices), batch_size=None, num_workers=3)
    for i, (key, (images, _, meta)) in enumerate(zip(indices, loader), 1):
        layers = selected_features(model, images.to(device))
        enhanced, _, residual = model.neck(layers)
        features = layers[-1]
        gallery[key] = model.readout(enhanced.contiguous()).cpu()
        if key in plan:
            anchor_features[key] = (features.cpu(), residual.cpu())
        coords[key] = meta['coordinates'].numpy()
        if i % 4 == 0:
            write(OUT/'progress.json', dict(phase='encoding_references', places=i, total=len(indices)))
    return gallery, anchor_features, coords


@torch.inference_mode()
def intervene(model, plan, gallery, anchor_features, coords, device):
    results = []
    for i, (key, negatives) in enumerate(plan.items(), 1):
        nearest = min(float(distance_metres(coords[key], coords[j]).min()) for j in negatives)
        if nearest < 25:
            raise ValueError('Potential false negative within 25 m')
        for view in ANCHOR_VIEWS:
            last, residual = [values[view].to(device) for values in anchor_features[key]]
            features, norms, relative, error = make_interventions(last, residual)
            desc = torch.cat([model.readout(part.contiguous()).cpu() for part in features.split(4)])
            margins = []
            for split, negatives_split in enumerate((negatives[::2], negatives[1::2])):
                positive_score = desc @ gallery[key][(view + 1 + split) % 4]
                negative_desc = torch.cat([gallery[j] for j in negatives_split])
                negative_score = (desc @ negative_desc.T).amax(dim=1)
                margins.append((positive_score - negative_score).tolist())
            results.append(dict(place=key, view=view, relative_budget=float(relative),
                                max_budget_error=error, strongest_energy_tile=int(norms.argmax()),
                                margins=margins))
        write(OUT/'progress.json', dict(phase='region_interventions', places=i, total=len(plan)))
    return results


def estimate(values, locations):
    grouped = np.array([values[locations == k].mean() for k in np.unique(locations)])
    rng = np.random.default_rng(42)
    sample = rng.choice(grouped, size=(5000, len(grouped)), replace=True).mean(axis=1)
    return dict(mean=float(grouped.mean()), ci95=np.quantile(sample, [.025, .975]).tolist(),
                positive_places=int((grouped > 0).sum()), places=len(grouped))


def summarize(rows):
    locations = np.array([r['place'] for r in rows])
    raw = np.array([r['margins'] for r in rows])
    regions = raw[:, :, 2:]
    uniform = raw[:, :, 1]
    zero = raw[:, :, 0]
    maximum = regions.max(axis=2)
    index = np.arange(len(rows))
    chosen = regions.argmax(axis=2)
    # Select on one gallery and evaluate only on the other, symmetrically.
    transferred = regions[index[:, None], [1, 0], chosen]
    random = regions.mean(axis=2)
    energy = regions[index, :, [r['strongest_energy_tile'] for r in rows]]
    paired = lambda a, b: estimate((a - b).mean(axis=1), locations)
    return dict(queries=len(rows), gallery_trials=2*len(rows),
        relative_budget_percentiles=np.quantile([r['relative_budget'] for r in rows], [.1, .5, .9]).tolist(),
        max_budget_error=max(r['max_budget_error'] for r in rows),
        experiment_1=dict(uniform_vs_zero=paired(uniform, zero),
            same_gallery_best_vs_uniform=paired(maximum, uniform),
            within_gallery_regional_spread=estimate((maximum-regions.min(axis=2)).mean(axis=1), locations),
            trials_with_mixed_sign=int(((regions.max(axis=2)>uniform)&(regions.min(axis=2)<uniform)).sum())),
        experiment_2=dict(transferred_vs_uniform=paired(transferred, uniform[:, ::-1]),
            transferred_vs_random=paired(transferred, random[:, ::-1]),
            transferred_vs_energy=paired(transferred, energy[:, ::-1]),
            same_best_region=int((chosen[:, 0] == chosen[:, 1]).sum())))


def main(args):
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == 'cuda':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != pilot.GPU or torch.cuda.device_count() != 1:
            raise ValueError('Expected the existing experiment card as the only visible device')
        torch.cuda.set_per_process_memory_fraction(.20, 0)
    config = rules.settings(args.resume)
    source = verify(REFERENCE)
    verify(pilot.ARM)
    data, cache, _ = rules.context(config)
    original = source['local_negatives']['diagnostic']
    plan = {int(i): js for i, js in original.items()}
    open_contract(OUT, dict(code=code_hash(Path(__file__)), a1=sha(pilot.ARM/'completed.json'),
        sources=sha(REFERENCE/'completed.json'), plan=original, device=type(device).__name__+':'+device.type,
        grid=GRID, budget_fraction=FRACTION, anchor_views=list(ANCHOR_VIEWS)), args.resume)
    if (OUT/'completed.json').exists():
        verify(OUT)
        return
    write(OUT/'progress.json', dict(phase='loading_a1'))
    print(f'Running two diagnostics on {len(plan)} locations using {device}', flush=True)
    places = MatchedPlaces(data, cache['train_indices'], 99)
    model = build(config, device)
    gallery, features, coordinates = collect(model, places, plan, device)
    rows = intervene(model, plan, gallery, features, coordinates, device)
    summary = summarize(rows)
    write(OUT/'query_margins.json', rows)
    write(OUT/'summary.json', summary)
    print(summary, flush=True)
    write(OUT/'progress.json', dict(phase='complete'))
    seal(OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    options = parser.parse_args()
    run_smoke()
    if not options.smoke:
        os.chdir(ROOT)
        with Path('logs/chapter3_region_margin_intervention_v1.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main(options)
