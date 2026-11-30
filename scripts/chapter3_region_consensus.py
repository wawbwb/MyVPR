"""Compare one-view and multi-view regional support at matched null coverage."""

import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_region_budget_pilot as pilot
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import MatchedPlaces, code_hash, seal, sha, verify, write
from src.slgd_hard_protocol import distance_metres

REFERENCE = Path('logs/chapter3_region_budget_pilot_regional_v1')
OUT = Path('logs/chapter3_region_consensus_v1')
NULL_COVERAGE = .02
SUPPORT = {'single_support': 1, 'two_view_support': 2}


@torch.inference_mode()
def extract(model, places, indices, phase):
    loader = DataLoader(Subset(places, indices), batch_size=None, num_workers=4)
    bank, coords = [], []
    for i, (images, _, meta) in enumerate(loader):
        last = model.features(images.cuda())[-1]
        regions = F.avg_pool2d(last, 2)
        regions = regions - regions.mean((2, 3), keepdim=True)
        bank.append(F.normalize(regions.flatten(2).transpose(1, 2), dim=-1))
        coords.append(meta['coordinates'].tolist())
        if (i + 1) % 4 == 0:
            write(OUT/'progress.json', dict(phase=phase, places=i+1, total=len(indices)))
    return bank, coords


def collect_support(anchor, other):
    scores = torch.full((4, anchor.shape[1], 4), -torch.inf)
    tiles = torch.full(scores.shape, -1, dtype=torch.int64)
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            matches = pilot.correspondences(anchor[a], other[b])
            source, target = matches[:, :2].long().unbind(1)
            scores[a, source, b] = matches[:, 2]
            tiles[a, source, b] = target
    return scores, tiles


def build_records(bank, coordinates, indices):
    flat = np.asarray(coordinates).reshape(-1, 2)
    n = len(bank)
    distances = distance_metres(flat, flat).reshape(n, 4, n, 4).min(axis=(1, 3))
    distances[distances < pilot.POLICY['safe_distance_m']] = np.inf
    if not np.isfinite(distances).any(axis=1).all():
        raise ValueError('No GPS-safe negative nearest place')
    positives, negatives = [], []
    for i, anchor in enumerate(bank):
        j = int(distances[i].argmin())
        positives.append((indices[i], indices[i], *collect_support(anchor, anchor)))
        negatives.append((indices[i], indices[j], *collect_support(anchor, bank[j])))
    return positives, negatives


def support_score(record, required):
    return record[2].topk(required, dim=-1).values[..., -1]


def calibration_threshold(negatives, required):
    null = torch.cat([support_score(row, required).reshape(-1) for row in negatives])
    count = max(1, int(null.numel() * NULL_COVERAGE))
    threshold = null.topk(count).values[-1]
    if not bool(threshold.isfinite()):
        raise ValueError('Insufficient finite negative scores for the prespecified null coverage')
    return float(threshold)


def select(records, required, threshold):
    selected, counts = [], []
    for left, right, scores, tiles in records:
        mask = (scores >= threshold).sum(dim=-1) >= required
        counts.extend(mask.sum(dim=1).tolist())
        for view, tile in mask.nonzero().tolist():
            supports = [dict(view=j, tile=int(tiles[view, tile, j]),
                             score=float(scores[view, tile, j]))
                        for j in range(4) if scores[view, tile, j] >= threshold]
            selected.append(dict(left_place=left, right_place=right, view=view, tile=tile,
                                 supports=supports))
    summary = dict(views=len(counts), regions_per_view=float(np.mean(counts)),
                   median_regions=float(np.median(counts)),
                   coverage=float(np.mean(counts) / records[0][2].shape[1]),
                   views_with_at_least_5=int(np.count_nonzero(np.asarray(counts) >= 5)))
    return summary, selected


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != pilot.GPU or torch.cuda.device_count() != 1:
        raise ValueError('Expected single visible experiment GPU')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.50, 0)
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference = verify(REFERENCE)
        args = rules.settings(True)
        data, cache, _ = rules.context(args)
        indices = reference['positions']
        place_ids = [str(data.places_ids[cache['train_indices'][i]]) for i in indices]
        if place_ids != reference['place_ids']:
            raise ValueError('Historical calibration/diagnostic locations differ')
        open_contract(OUT, dict(reference=sha(REFERENCE/'completed.json'),
            code=code_hash(Path(__file__)), pilot_code=code_hash(Path(pilot.__file__)),
            null_coverage=NULL_COVERAGE, support=SUPPORT, positions=indices), args.resume)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json', dict(phase='loading_official_encoder'))
        places = MatchedPlaces(data, cache['train_indices'], 99)
        model, _ = rules.build(args)
        model.eval().requires_grad_(False)
        n = reference['policy']['places_per_split']
        thresholds, report = {}, {}
        for phase, subset in (('calibration', indices[:n]), ('diagnostic', indices[n:])):
            bank, coordinates = extract(model, places, subset, phase)
            positive, negative = build_records(bank, coordinates, subset)
            rows, picks = {}, {}
            for name, required in SUPPORT.items():
                if phase == 'calibration':
                    thresholds[name] = calibration_threshold(negative, required)
                pos, pos_picks = select(positive, required, thresholds[name])
                neg, neg_picks = select(negative, required, thresholds[name])
                rows[name] = dict(positive=pos, negative=neg)
                picks[name] = dict(positive=pos_picks, negative=neg_picks)
            print(phase, rows, flush=True)
            report[phase] = rows
            write(OUT/f'{phase}_regions.json', picks)
        write(OUT/'summary.json', dict(thresholds=thresholds, splits=report))
        write(OUT/'progress.json', dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
