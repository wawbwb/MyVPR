"""Frozen-checkpoint probe of the existing shared-limit complement."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.chapter3_injection import POLICY
from scripts.conv_official_boq import benchmark_datasets
from scripts.conv_official_diagnosis import author, load_parameters, make_adapter
from scripts.hcen_module_ablation import wait_gpu
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import code_hash, parameter_hash, read, seal, sha, verify, write
from src.hcen_plain_protocol import canonical_features
from src.models.chapter3_injection import InjectionFactorialNeck, inject
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features

SOURCE = Path('logs/chapter3_injection_v2')
OUTPUT = Path('logs/chapter3_complement_probe_v1')
REFERENCE = Path('logs/conv_official_boq_v1')
ARMS = ('last_shared', 'cross_shared')
SCALES = (0, 1, 2)
KS = (1, 5, 10, 20)


def best_pair(scores, gt):
    """Best positive and best negative in the full gallery, per query."""
    if len(gt) != len(scores):
        raise ValueError('Query and label counts differ')
    columns = [np.asarray(indices, dtype=np.int64).reshape(-1) for indices in gt]
    if any(np.any((ids < 0) | (ids >= scores.shape[1])) for ids in columns):
        raise ValueError('Ground truth outside the gallery')
    lengths = np.asarray([len(ids) for ids in columns])
    rows = torch.as_tensor(np.repeat(np.arange(len(gt)), lengths), device=scores.device)
    cols = torch.as_tensor(np.concatenate(columns), device=scores.device)
    pos = scores.new_full((len(gt),), -torch.inf)
    pos.scatter_reduce_(0, rows, scores[rows, cols], reduce='amax')
    scores[rows, cols] = -torch.inf
    return pos, scores.amax(dim=1)


def score_descriptors(array, dataset):
    descriptors = torch.as_tensor(array, device='cuda')
    db, queries = descriptors[:dataset.num_references], descriptors[dataset.num_references:]
    predictions, positives, negatives = [], [], []
    for start in range(0, len(queries), 16):
        scores = queries[start:start+16] @ db.T
        predictions.append(scores.topk(20, dim=1).indices.cpu().numpy())
        pos, neg = best_pair(scores, dataset.ground_truth[start:start+len(scores)])
        positives.extend(pos.cpu().tolist())
        negatives.extend(neg.cpu().tolist())
    ranked = np.concatenate(predictions)
    hits = np.asarray([[np.isin(row[:k], gt).any() for k in KS]
                       for row, gt in zip(ranked, dataset.ground_truth)])
    margin = np.asarray(positives) - np.asarray(negatives)
    clean = lambda x: [float(v) if np.isfinite(v) else None for v in x]
    return dict(recall_counts=hits.sum(axis=0).tolist(), outcomes=hits[:, 0].tolist(),
                predictions=ranked.tolist(), best_positive=clean(positives),
                best_negative=clean(negatives), margin=clean(margin))


def models_for(args, parents):
    visual = author(args)
    models = {}
    for arm, path in parents.items():
        m = make_adapter(visual, POLICY['rho'])
        m.fusion_layers = tuple(POLICY['layers'])
        m.features = MethodType(selected_features, m)
        m.neck = InjectionFactorialNeck(m.neck, arm, dim=POLICY['dim'], rank=POLICY['rank']).cuda()
        state = load_parameters(m, path/'last.pt')
        prior = read(path/'summary.json')
        if (state['steps'] != POLICY['steps'] or state['contract_sha256'] != sha(path/'contract.json')
                or parameter_hash(m) != prior['final_parameter_sha256']):
            raise ValueError(f'Checkpoint identity differs: {arm}')
        models[arm] = m.eval().requires_grad_(False)
    return models


@torch.inference_mode()
def encode(models, dataset, output, workers):
    descriptors = {arm: {scale: np.empty((len(dataset), 12288), np.float32) for scale in SCALES}
                   for arm in ARMS}
    feature_stats = {arm: {scale: np.empty((len(dataset), 2), np.float32) for scale in SCALES}
                     for arm in ARMS}
    loader = DataLoader(dataset, batch_size=16, num_workers=workers)
    for batch, (images, ids) in enumerate(loader):
        if ids.tolist() != list(range(batch*16, batch*16+len(ids))):
            raise ValueError('Image order differs')
        for pixels, indices in zip(images.cuda().split(4), ids.split(4)):
            index = indices.numpy()
            features = canonical_features(models[ARMS[0]].features(pixels))
            last = features[-1]
            norm = last.flatten(1).norm(dim=1).clamp_min(1e-8)
            for arm, model in models.items():
                raw = {}
                def capture_anchor(_m, _i, value):
                    raw['anchor'] = value
                def capture_addition(_m, _i, value):
                    raw['addition'] = value[0]
                a = model.neck.up.register_forward_hook(capture_anchor)
                b = model.neck.complement.register_forward_hook(capture_addition)
                try:
                    mixed, _, reference = model.neck(features)
                finally:
                    a.remove()
                    b.remove()
                anchor_only = inject(last, raw['anchor'], torch.zeros_like(raw['addition']), False)
                for scale in SCALES:
                    delta = inject(last, raw['anchor'], scale*raw['addition'], False)
                    if scale == 1 and not torch.equal(delta, reference):
                        raise ValueError('Original residual does not reproduce')
                    desc = model.readout(mixed if scale == 1 else last+delta)
                    if (not bool(torch.isfinite(desc).all()) or
                            float((desc.norm(dim=1)-1).abs().max()) > 1e-4):
                        raise ValueError('Invalid descriptor')
                    descriptors[arm][scale][index] = desc.cpu().numpy()
                    relative_residual = delta.flatten(1).norm(dim=1)/norm
                    if float(relative_residual.max()) > POLICY['rho'] + 1e-6:
                        raise ValueError('Feature residual cap exceeded')
                    feature_stats[arm][scale][index, 0] = relative_residual.cpu().numpy()
                    feature_stats[arm][scale][index, 1] = (
                        (delta-anchor_only)
                        .flatten(1).norm(dim=1)/norm).cpu().numpy()
        if batch % 25 == 0 or batch+1 == len(loader):
            write(output/'progress.json', dict(phase='encoding', dataset=dataset.dataset_name,
                                               batches=batch+1, total=len(loader)))
    return descriptors, feature_stats


def changes(values, reference, mask):
    delta = np.asarray(values, float) - np.asarray(reference, float)
    delta = delta[mask & np.isfinite(delta)]
    if not len(delta):
        return dict(n=0)
    return dict(n=len(delta), mean=float(delta.mean()), median=float(np.median(delta)),
                positive=int((delta > 1e-6).sum()), negative=int((delta < -1e-6).sum()))


def summarize(rows, official, nref):
    masks = {'all': np.ones(len(official), bool), 'official_r1_errors': ~np.asarray(official, bool)}
    table, differential = {}, {}
    for arm in ARMS:
        table[arm] = {}
        base = rows[arm]['0']
        for scale in SCALES:
            x = rows[arm][str(scale)]
            table[arm][str(scale)] = dict(
                recall_counts=x['recall_counts'], vs_off=exact_paired(base['outcomes'], x['outcomes']),
                margin_vs_off={name: changes(x['margin'], base['margin'], mask)
                               for name, mask in masks.items()},
                query_mean_residual=x['query_mean_residual'],
                query_mean_effect=x['query_mean_effect'],
                query_mean_descriptor_drift=x['query_mean_descriptor_drift'])
    for scale in (1, 2):
        effect = lambda arm: np.asarray(rows[arm][str(scale)]['margin'], float) - np.asarray(rows[arm]['0']['margin'], float)
        differential[str(scale)] = {name: changes(effect('cross_shared'), effect('last_shared'), mask)
                                    for name, mask in masks.items()}
    return dict(queries=len(official), references=nref, results=table, cross_minus_last_margin_gain=differential)


def run(args):
    parents = {a: SOURCE/f'train_{a}' for a in ARMS}
    aggregate = verify(SOURCE/'train_aggregate')
    verify(REFERENCE/'baseline')
    contracts = {a: verify(p) for a, p in parents.items()}
    for a, path in parents.items():
        if sha(path/'completed.json') != aggregate['completed'][a]:
            raise ValueError(f'Source seal differs: {a}')
        for name, digest in contracts[a]['benchmark_metadata'].items():
            if sha(name) != digest:
                raise ValueError(f'Benchmark metadata differs: {name}')
    contract = dict(version=1, size=322, scales=list(SCALES), checkpoint_seals=aggregate['completed'],
                    baseline_seal=sha(REFERENCE/'baseline/completed.json'),
                    code={p: code_hash(ROOT/p) for p in {__file_rel__, *aggregate['code']}},
                    diagnostic_only=True, no_training=True)
    if any(contract['code'][p] != h for p, h in aggregate['code'].items()):
        raise ValueError('Sealed training source changed')
    open_contract(OUTPUT, contract, args.resume)
    if (OUTPUT/'completed.json').is_file():
        verify(OUTPUT)
        return
    models = models_for(SimpleNamespace(official_cache=Path('.cache/boq_official_v1'),
        dino_source=Path('/home/wt/.cache/torch/hub/facebookresearch_dinov2_main'),
        reference=REFERENCE), parents)
    summary = {}
    for dataset in benchmark_datasets(322):
        tag = dataset.dataset_name
        original_tag = f'{tag}_322.json'
        baseline = read(REFERENCE/'baseline'/original_tag)
        save_path = OUTPUT/f'{tag}.json'
        if save_path.is_file():
            summary[tag] = read(save_path)['summary']
            continue
        arrays, stats = encode(models, dataset, OUTPUT, args.workers)
        rows = {arm: {} for arm in ARMS}
        nref = dataset.num_references
        for arm in ARMS:
            expected = read(parents[arm]/original_tag)
            for scale in SCALES:
                write(OUTPUT/'progress.json', dict(phase='scoring', dataset=tag, arm=arm, scale=scale))
                row = score_descriptors(arrays[arm][scale], dataset)
                if scale == 1 and row['outcomes'] != expected['outcomes']:
                    raise ValueError(f'Original R@1 outcomes failed to reproduce: {tag}/{arm}')
                row['query_mean_residual'], row['query_mean_effect'] = map(float, stats[arm][scale][nref:].mean(axis=0))
                drift = np.linalg.norm(arrays[arm][scale][nref:] - arrays[arm][0][nref:], axis=1)
                row['query_mean_descriptor_drift'] = float(drift.mean())
                row['query_descriptor_drift'] = drift.tolist()
                row['query_residual_effect'] = stats[arm][scale][nref:, 1].tolist()
                rows[arm][str(scale)] = row
        summary[tag] = summarize(rows, baseline['outcomes'], nref)
        write(save_path, dict(summary=summary[tag], variants=rows))
        del arrays, stats
    write(OUTPUT/'summary.json', dict(datasets=summary, diagnostic_only=True, no_training=True))
    write(OUTPUT/'progress.json', dict(phase='complete'))
    seal(OUTPUT)


__file_rel__ = str(Path(__file__).resolve().relative_to(ROOT))


if __name__ == '__main__':
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        p.error('Expose physical GPU1 only')
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The legacy wait helper writes its status; keep it outside the sealed output.
        wait_gpu(SimpleNamespace(root=Path('logs/chapter3_complement_probe_v1_gpu')))
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(.65, 0)
        run(args)
