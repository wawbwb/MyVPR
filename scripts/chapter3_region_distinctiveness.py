"""Test a regional revisit score against geographically selected distractors."""

import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_region_consensus as consensus
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import tensor_hash
from scripts.train_slgd import MatchedPlaces, code_hash, read, seal, sha, verify, write
from src.models.official_boq import load_official
from src.official_layer_selection import selected_features
from src.slgd_hard_protocol import distance_metres

OUT = Path('logs/chapter3_region_distinctiveness_v1')
DISTRACTORS = 3
MIN_NULL_DISTANCE = 25


@torch.inference_mode()
def extract(visual, places, indices, phase):
    model = SimpleNamespace(visual=visual, fusion_layers=(12, 12, 12))
    loader = DataLoader(Subset(places, indices), batch_size=None, num_workers=4)
    bank, coords = [], []
    for i, (images, _, meta) in enumerate(loader, 1):
        last = selected_features(model, images)[-1]
        regions = F.avg_pool2d(last, 2)
        regions = regions - regions.mean((2, 3), keepdim=True)
        bank.append(F.normalize(regions.flatten(2).transpose(1, 2), dim=-1))
        coords.append(meta['coordinates'].tolist())
        if i % 4 == 0:
            write(OUT/'progress.json', dict(phase=phase, places=i, total=len(indices)))
    return bank, coords


def records(bank, coordinates, indices, planned=None):
    flat = np.asarray(coordinates).reshape(-1, 2)
    n = len(bank)
    distances = distance_metres(flat, flat).reshape(n, 4, n, 4).min(axis=(1, 3))
    distances[distances < MIN_NULL_DISTANCE] = np.inf
    if planned is None:
        neighbors = distances.argsort(axis=1, kind='stable')[:, :DISTRACTORS+1]
        anchors = list(range(n))
    else:
        positions = {place: i for i, place in enumerate(indices)}
        anchors = [positions[i] for i in planned]
        neighbors = np.asarray([[positions[j] for j in planned[i]] for i in planned])
    selected_distances = distances[np.asarray(anchors)[:, None], neighbors]
    if not np.isfinite(selected_distances).all():
        raise ValueError('Insufficient distinct GPS-safe negative locations')
    rows = {method: {'positive': [], 'negative': []} for method in ('match', 'margin')}
    for i, candidates in zip(anchors, neighbors):
        source = bank[i]
        probe, *background = candidates
        tiles = torch.cat([bank[j].flatten(0, 1) for j in background])
        adverse = (source @ tiles.T).amax(dim=-1)
        for role, j in (('positive', i), ('negative', probe)):
            scores, targets = consensus.collect_support(source, bank[j])
            margins = scores - adverse[..., None]
            rows['match'][role].append((indices[i], indices[j], scores, targets))
            rows['margin'][role].append((indices[i], indices[j], margins, targets))
    return rows, dict(null_probe_median_m=float(np.median(selected_distances[:, 0])),
        background_median_m=float(np.median(selected_distances[:, 1:])),
        background_within_1km=int((selected_distances[:, 1:] <= 1000).sum()),
        background_total=int(selected_distances[:, 1:].size))


def local_plan(data, train_indices, groups):
    coords = data.dataframe.groupby(level=0)[['lat', 'lon']].median()
    ids = [data.places_ids[i] for i in train_indices]
    coords = coords.loc[ids].to_numpy()
    exclude = {i for subset in groups.values() for i in subset}
    order = np.random.default_rng(42).permutation(len(ids))
    result = {}
    for k, (phase, subset) in enumerate(groups.items()):
        pool = np.asarray([i for i in order[k::2] if i not in exclude])
        d = distance_metres(coords[subset], coords[pool])
        # A buffer around 25 m protects against the original views' GPS variation.
        d[(d < 75) | (d > 900)] = np.inf
        nearest = d.argsort(axis=1, kind='stable')[:, :DISTRACTORS+1]
        plans = {str(i): pool[row].tolist() for i, row, distance in zip(subset, nearest, d)
                 if np.isfinite(distance[row]).all()}
        if len(plans) < 16:
            raise ValueError(f'Only {len(plans)} anchors have four nearby controls in {phase}')
        result[phase] = plans
    return result


def main(resume, local_negatives):
    global OUT
    if local_negatives:
        OUT = Path('logs/chapter3_region_distinctiveness_local_v1')
    os.chdir(ROOT)
    torch.set_num_threads(6)
    args = rules.settings(resume)
    reference = verify(consensus.REFERENCE)
    old = verify(consensus.OUT)
    indices = reference['positions']
    if old['positions'] != indices:
        raise ValueError('Regional consensus and pilot populations differ')
    data, cache, source = rules.context(args)
    if [str(data.places_ids[cache['train_indices'][i]]) for i in indices] != reference['place_ids']:
        raise ValueError('Source locations differ')
    n = reference['policy']['places_per_split']
    groups = dict(calibration=indices[:n], diagnostic=indices[n:])
    plans = local_plan(data, cache['train_indices'], groups) if local_negatives else None
    open_contract(OUT, dict(code=code_hash(Path(__file__)),
        consensus_code=code_hash(Path(consensus.__file__)),
        reference=sha(consensus.OUT/'completed.json'), positions=indices,
        dataset=source['config']['metadata'],
        distractors=DISTRACTORS, min_distance=MIN_NULL_DISTANCE, null_coverage=consensus.NULL_COVERAGE,
        device='cpu', local_negatives=plans), resume)
    if (OUT/'completed.json').exists():
        verify(OUT)
        return
    write(OUT/'progress.json', dict(phase='loading_official_encoder'))
    visual = load_official(args.official_cache, args.dino_source, 'cpu')
    if tensor_hash(visual) != read(args.reference/'baseline/summary.json')['frozen_tensor_sha256']:
        raise ValueError('Official feature weights differ')
    places = MatchedPlaces(data, cache['train_indices'], 99)
    thresholds, report = {}, {}
    for phase, subset in groups.items():
        plan = None
        if plans:
            plan = {int(i): j for i, j in plans[phase].items()}
            subset = list(dict.fromkeys([*plan, *(j for js in plan.values() for j in js)]))
        bank, coords = extract(visual, places, subset, phase)
        rows, distances = records(bank, coords, subset, plan)
        metrics, samples = {}, {}
        for method, controls in rows.items():
            if phase == 'calibration':
                thresholds[method] = consensus.calibration_threshold(controls['negative'], 1)
            metrics[method], samples[method] = {}, {}
            for role, group in controls.items():
                metrics[method][role], samples[method][role] = consensus.select(
                    group, 1, thresholds[method])
        print(phase, metrics, distances, flush=True)
        report[phase] = dict(metrics=metrics, distances=distances)
        write(OUT/f'{phase}_regions.json', samples)
    write(OUT/'summary.json', dict(thresholds=thresholds, splits=report))
    write(OUT/'progress.json', dict(phase='complete'))
    seal(OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--local-negatives', action='store_true')
    opts = parser.parse_args()
    main(opts.resume, opts.local_negatives)
