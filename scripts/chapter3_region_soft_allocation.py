"""Test frozen-gallery soft region allocation under two matched budgets."""

import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts import chapter3_region_budget_pilot as pilot
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import MatchedPlaces, code_hash, read, seal, sha, verify, write

OUT = Path('logs/chapter3_region_soft_allocation_v2')
BUDGETS = ('single_region_budget', 'nominal_budget')
ARMS = ('uniform', 'guided', 'shuffled', 'energy')
TOP_K = 4
EXTRA_ENERGY_FRACTION = .2


def masks(last):
    h, w = last.shape[-2:]
    grid = intervention.GRID
    if h % grid or w % grid:
        raise ValueError('Expected grid-aligned input')
    row = torch.arange(h) // (h // grid)
    col = torch.arange(w) // (w // grid)
    return row[:, None] * grid + col


def boost(energy, tile_map, selected):
    keep = (tile_map[..., None] == torch.as_tensor(selected)).any(dim=-1)
    share = energy[keep].sum() / energy.sum()
    if not bool(torch.isfinite(share)) or share <= 0:
        raise ValueError('Selected regions carry no residual')
    fraction = EXTRA_ENERGY_FRACTION
    return (1 - fraction + keep * (fraction / share)).sqrt()


def make_allocations(last, residual, selection_scores, permutation):
    tile_map = masks(last)
    energy = residual.square().sum(dim=0)
    tile_energy = torch.stack([energy[tile_map == i].sum()
                               for i in range(intervention.GRID**2)])
    low_fraction = tile_energy.min().sqrt() / residual.norm()
    chosen = np.argsort(-selection_scores, kind='stable')[:TOP_K]
    # Permute the entire assigned weight map by tile. This preserves the
    # distribution of multipliers even where native tile energies differ.
    guided = boost(energy, tile_map, chosen)
    permuted = guided.reshape(intervention.GRID, guided.shape[0] // intervention.GRID,
                              intervention.GRID, guided.shape[1] // intervention.GRID)
    tiles = permuted.permute(0, 2, 1, 3).flatten(0, 1)
    shuffled = tiles[permutation].view(intervention.GRID, intervention.GRID,
                                     *tiles.shape[-2:]).permute(0, 2, 1, 3).reshape_as(guided)
    energy_selected = torch.argsort(tile_energy, descending=True, stable=True)[:TOP_K]
    controls = (torch.ones_like(guided), guided, shuffled,
                boost(energy, tile_map, energy_selected))
    deltas, checks = [], {}
    for name, factor in zip(BUDGETS, (low_fraction, 1.)):
        source = factor * residual
        values, errors = [], []
        for weights in controls:
            # Leave numerical headroom when multiplying the clipped scale
            # by FP32 residual vectors, then check against the original cap.
            cap_input = last[None] * (1 - 4e-6)
            value = pilot.allocate(cap_input, source[None], weights[None])[0]
            target = pilot.POLICY['budget_fraction'] * source.norm()
            error = (value.norm() / target - 1).abs()
            excess = (value.norm(dim=0) - pilot.POLICY['patch_cap'] * last.norm(dim=0)).max()
            if not bool(torch.isfinite(value).all()) or error > 1e-4 or excess > 1e-6:
                raise ValueError(f'Soft allocation budget/cap violation: {error}, {excess}')
            values.append(value)
            errors.append(float(error))
        checks[name] = dict(relative_budget=float(values[0].norm() / last.norm()),
            max_budget_error=max(errors),
            guided_selected_energy=[float(value.square().sum(dim=0)[
                (tile_map[..., None] == torch.as_tensor(chosen)).any(dim=-1)].sum() /
                value.square().sum()) for value in values])
        deltas.extend(values)
    return last[None] + torch.stack(deltas), checks


def smoke():
    inputs = torch.ones(8, 20, 20)
    result, checks = make_allocations(inputs, .02 * inputs, np.arange(16), torch.arange(15, -1, -1))
    if result.shape != (8, 8, 20, 20) or (result[1] == result[2]).all():
        raise ValueError('Regional soft allocation smoke test failed')
    if abs(checks['single_region_budget']['relative_budget'] - .004) > 1e-5:
        raise ValueError('Low budget differs from previous intervention')


@torch.inference_mode()
def evaluate(model, plan, gallery, anchor_features, previous):
    rows = []
    for i, (place, negatives) in enumerate(plan.items(), 1):
        for view in intervention.ANCHOR_VIEWS:
            old = previous[(place, view)]
            last, residual = (values[view] for values in anchor_features[place])
            rng = torch.Generator().manual_seed(42 + 4*place + view)
            perm = torch.randperm(intervention.GRID**2, generator=rng)
            variants, all_checks = [], []
            for scores in old['margins']:
                value, checks = make_allocations(last, residual, np.asarray(scores[2:]), perm)
                variants.append(value)
                all_checks.append(checks)
            desc = torch.cat([model.readout(part.contiguous()) for part in
                              torch.cat(variants).split(4)])
            desc = desc.reshape(2, len(BUDGETS), len(ARMS), -1)
            margins = []
            for split, negatives_split in enumerate((negatives[::2], negatives[1::2])):
                # Evaluate weights selected only on the opposite reference set.
                current = desc[1-split]
                positive_score = current @ gallery[place][(view + 1 + split) % 4]
                neg_bank = torch.cat([gallery[j] for j in negatives_split])
                negative_score = (current @ neg_bank.T).amax(dim=-1)
                margins.append((positive_score-negative_score).tolist())
            actual_low = all_checks[0][BUDGETS[0]]['relative_budget']
            if abs(actual_low / old['relative_budget'] - 1.) > 1e-4:
                raise ValueError('Low-budget experiment no longer matches the frozen source')
            for split in range(2):
                previous_uniform = old['margins'][split][1]
                if abs(margins[split][0][0] - previous_uniform) > 1e-5:
                    raise ValueError('Uniform control did not reproduce prior split')
            rows.append(dict(place=place, view=view, checks=all_checks, margins=margins))
        write(OUT/'progress.json', dict(phase='soft_allocation', places=i, total=len(plan)))
    return rows


def summarize(rows):
    locations = np.asarray([row['place'] for row in rows])
    values = np.asarray([row['margins'] for row in rows])
    report = {}
    for i, budget in enumerate(BUDGETS):
        mean = values[:, :, i]
        checks = [c[budget] for row in rows for c in row['checks']]
        report[budget] = dict(
            relative_budget_median=float(np.median([c['relative_budget'] for c in checks])),
            max_budget_error=max(c['max_budget_error'] for c in checks),
            selected_energy_share=dict(zip(ARMS, np.mean(
                [c['guided_selected_energy'] for c in checks], axis=0).tolist())),
            comparisons={ARMS[j]: intervention.estimate((mean[..., 1]-mean[..., j]).mean(axis=1),
                                                       locations) for j in (0, 2, 3)})
    return dict(queries=len(rows), reference_evaluations=2*len(rows), experiments=report)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    smoke()
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference = verify(intervention.OUT)
        if reference['a1'] != sha(pilot.ARM/'completed.json') or reference['grid'] != intervention.GRID:
            raise ValueError('Frozen A1/grid differs')
        args = rules.settings(True)
        open_contract(OUT, dict(code=code_hash(Path(__file__)), budgets=list(BUDGETS), arms=list(ARMS),
            reference=sha(intervention.OUT/'completed.json'), device='cpu', top_k=TOP_K,
            extra_energy_fraction=EXTRA_ENERGY_FRACTION), args.resume)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json', dict(phase='verifying_references'))
        data, cache, _ = rules.context(args)
        plan = {int(key): values for key, values in reference['plan'].items()}
        previous = {(row['place'], row['view']): row for row in
                    read(intervention.OUT/'query_margins.json')}
        places = MatchedPlaces(data, cache['train_indices'], 99)
        model = intervention.build(args, 'cpu')
        intervention.OUT = OUT
        gallery, features, _ = intervention.collect(model, places, plan, 'cpu')
        rows = evaluate(model, plan, gallery, features, previous)
        result = summarize(rows)
        write(OUT/'query_margins.json', rows)
        write(OUT/'summary.json', result)
        print(result, flush=True)
        write(OUT/'progress.json', dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
