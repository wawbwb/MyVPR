"""Rerank ambiguous A1+B candidates using fixed DINOv2 patch evidence."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_overlap_readout as shared

SOURCE = Path('logs/chapter3_c_rank_readout_v1')
OUT = Path('logs/chapter3_c_local_rerank_v1')
SIZE, GRID, K = 322, 23, 5
GAP, WEIGHT = .02, .25
ALLOCATOR_MIB = 2048
TOKEN_BATCH, PAIR_BATCH = 4, 16


@torch.inference_mode()
def local_scores(left, right):
    sim = left @ right.transpose(1, 2)
    scores, targets = sim.topk(2, dim=2)
    reverse, source = sim.topk(2, dim=1)
    dst = targets[:, :, 0]
    indices = torch.arange(GRID**2, device=left.device)
    mutual = source[:, 0].gather(1, dst) == indices
    forward_gap = scores[:, :, 0] - scores[:, :, 1]
    reverse_gap = (reverse[:, 0] - reverse[:, 1]).gather(1, dst)
    confidence = (torch.minimum(forward_gap, reverse_gap) / .05).clamp(0, 1)
    evidence = mutual * confidence * (scores[:, :, 0] - .45).clamp_min(0)

    x, y = indices % GRID, indices // GRID
    dx, dy = x[:, None] - x[None], y[:, None] - y[None]
    near = (dx.square() + dy.square() <= 36) & (dx.square() + dy.square() >= 4)
    valid = mutual[:, None] & near
    u, v = dst % GRID, dst // GRID
    rx = (u[:, :, None] - u[:, None, :]) - dx
    ry = (v[:, :, None] - v[:, None, :]) - dy
    consistent = (valid & (rx.square() + ry.square() <= 4)).sum(dim=2)
    support = consistent / valid.sum(dim=2).clamp_min(3)
    return torch.stack((evidence.mean(dim=1), (evidence * support).mean(dim=1)), dim=1)


def candidate_data(dataset, previous):
    report = shared.read(previous/'boq.json')
    candidates = np.asarray(report['predictions'], dtype=np.int64)[:, :K]
    cache = {}

    def rows(ids):
        starts = ids // shared.retrieval.SHARD * shared.retrieval.SHARD
        result = np.empty((*ids.shape, 12288), np.float32)
        for start in np.unique(starts):
            start = int(start)
            if start not in cache:
                f, marker = shared.retrieval.paths(previous/'boq', start)
                if shared.sha(f) != shared.read(marker)['sha256']:
                    raise ValueError(f'Baseline descriptor shard changed: {f}')
                cache[start] = np.load(f, mmap_mode='r', allow_pickle=False)
            mask = starts == start
            result[mask] = cache[start][ids[mask] - start]
        return result

    scores = []
    for i in range(0, len(candidates), 128):
        selected = candidates[i:i+128]
        q = rows(np.arange(i, i+len(selected)) + dataset.num_references)
        ref = rows(selected)
        scores.append(np.einsum('qd,qkd->qk', q, ref))
    scores = np.concatenate(scores)
    if not np.isfinite(scores).all() or (np.diff(scores, axis=1) > 1e-5).any():
        raise ValueError('Frozen candidates differ from the global similarity order')
    eligible = scores[:, :1] - scores <= GAP
    queries, slots = np.nonzero(eligible & (eligible.sum(axis=1, keepdims=True) > 1))
    return report, candidates, scores, queries, slots


@torch.inference_mode()
def extract(model, dataset, indices, folder):
    cache = torch.empty((len(indices), GRID**2, 768), dtype=torch.float16)
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=TOKEN_BATCH, num_workers=4)
    for batch, (images, ids) in enumerate(loader):
        start = batch * TOKEN_BATCH
        end = start + len(ids)
        if ids.tolist() != indices[start:end].tolist():
            raise ValueError('Local token dataset order changed')
        f = folder/f'tokens_{start:06}.pt'
        if f.exists():
            entry = torch.load(f, map_location='cpu', weights_only=True)
            if not torch.equal(entry['indices'], ids):
                raise ValueError('Cached local token image IDs changed')
            tokens = entry['tokens']
        else:
            features = shared.selected_features(model, images.cuda())[-1]
            if features.shape[1:] != (768, GRID, GRID):
                raise ValueError('Unexpected DINOv2 patch lattice')
            tokens = F.normalize(features.flatten(2).transpose(1, 2), dim=-1).half().cpu()
            shared.readout.atomic_save(f, dict(indices=ids, tokens=tokens))
        cache[start:end] = tokens
        if (batch+1) % 16 == 0 or end == len(indices):
            shared.write(OUT/'progress.json', dict(phase='local_tokens', dataset=dataset.dataset_name,
                                                  images=end, total=len(indices)))
            if end % 256 == 0 or end == len(indices):
                print('TOKENS', dataset.dataset_name, end, len(indices), flush=True)
    return cache


def rank_rows(report, candidates, global_score, local, selected, ground_truth):
    hits = np.asarray([np.isin(row, gt) for row, gt in zip(candidates, ground_truth)])
    original = hits[:, 0]
    if original.tolist() != report['outcomes']:
        raise ValueError('Baseline R@1 identity changed')
    variants, predictions = {}, {'boq': candidates[:, 0]}
    for name, evidence in zip(('appearance', 'geometry'), local):
        value = np.where(selected, global_score + WEIGHT * evidence, -np.inf)
        value[~selected.any(axis=1), 0] = global_score[~selected.any(axis=1), 0]
        best = value.argmax(axis=1)
        outcome = hits[np.arange(len(best)), best]
        eligible_error = (~original) & (hits & selected).any(axis=1) & (~hits & selected).any(axis=1)
        fixed = np.where(hits & selected, evidence, -np.inf).max(axis=1)
        wrong = np.where(~hits & selected, evidence, -np.inf).max(axis=1)
        variants[name] = dict(correct=int(outcome.sum()), top1_changed=int((best != 0).sum()),
            vs_boq=shared.exact_paired(original.tolist(), outcome.tolist()),
            reachable_error_local_wins=int((eligible_error & (fixed > wrong)).sum()),
            hits=outcome.tolist())
        predictions[name] = candidates[np.arange(len(best)), best]
    return hits, variants, predictions


@torch.inference_mode()
def evaluate(dataset, model):
    tag = f'{dataset.dataset_name}_{SIZE}'
    folder, previous = OUT/tag, SOURCE/tag
    identity = shared.verify(previous)
    if shared.retrieval.metadata(dataset) != identity['data']:
        raise ValueError('Dataset differs from A1+B source')
    shared.open_contract(folder, dict(source=shared.sha(previous/'completed.json'),
                                    run=shared.sha(OUT/'contract.json')), True)
    if (folder/'completed.json').exists():
        shared.verify(folder)
        return shared.read(folder/'comparison.json')
    report, candidates, scores, queries, slots = candidate_data(dataset, previous)
    selected = np.zeros_like(candidates, dtype=bool)
    selected[queries, slots] = True
    refs = candidates[queries, slots]
    images = np.unique(np.concatenate((queries + dataset.num_references, refs)))
    print('CANDIDATES', tag, 'queries', len(set(queries)), 'pairs', len(queries),
          'images', len(images), flush=True)
    evidence = np.zeros((2, *candidates.shape), dtype=np.float32)
    if len(images):
        tokens = extract(model, dataset, images, folder)
        qrows, rrows = np.searchsorted(images, queries + dataset.num_references), np.searchsorted(images, refs)
        for start in range(0, len(queries), PAIR_BATCH):
            take = slice(start, start+PAIR_BATCH)
            q = F.normalize(tokens[qrows[take]].cuda().float(), dim=-1)
            r = F.normalize(tokens[rrows[take]].cuda().float(), dim=-1)
            evidence[:, queries[take], slots[take]] = local_scores(q, r).T.cpu().numpy()
    hits, variants, predictions = rank_rows(report, candidates, scores, evidence, selected, dataset.ground_truth)
    subset = shared.audit_query_subset() if 'pitts' in tag else []
    truth = hits[:, 0].tolist()
    subgroup = {}
    if subset:
        base = [truth[i] for i in subset]
        subgroup = {name: shared.exact_paired(base, [value['hits'][i] for i in subset])
                    for name, value in variants.items()}
    for values in variants.values():
        del values['hits']
    result = dict(queries=len(hits), baseline_correct=sum(truth), scored_queries=len(set(queries)),
        scored_pairs=len(queries), scored_images=len(images), top5_reachable_errors=int((~hits[:, 0] & hits.any(1)).sum()),
        gated_reachable_errors=int((~hits[:, 0] & (hits & selected).any(1)).sum()),
        variants=variants, pitts_yaw_subset=subgroup)
    np.savez_compressed(folder/'scores.npz', candidates=candidates, global_scores=scores,
        local_appearance=evidence[0], local_geometry=evidence[1], selected=selected, **predictions)
    shared.write(folder/'comparison.json', result)
    shared.seal(folder)
    print('EVAL', tag, result['baseline_correct'],
          {name: v['correct'] for name,v in variants.items()}, flush=True)
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    gpu = shared.budget.GPU
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free, temp = map(int, subprocess.check_output(['nvidia-smi', '-i', gpu,
            '--query-gpu=memory.free,temperature.gpu', '--format=csv,noheader,nounits'],
            text=True).strip().split(','))
        if free < ALLOCATOR_MIB+512 or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
            raise ValueError(f'Expected established GPU with sufficient memory. Free MiB: {free}')
        torch.cuda.set_per_process_memory_fraction(ALLOCATOR_MIB * 1024**2 /
            torch.cuda.get_device_properties(0).total_memory, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        shared.verify(SOURCE)
        shared.open_contract(OUT, dict(code=shared.code_hash(Path(__file__)),
            source=shared.sha(SOURCE/'completed.json'), size=SIZE, top_k=K, gap=GAP,
            evidence_weight=WEIGHT), True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        print(f'GPU ready: {free} MiB free, {temp} C, allocator cap {ALLOCATOR_MIB} MiB', flush=True)
        model = shared.intervention.build(shared.rules.settings(True), torch.device('cuda'))
        results = {ds.dataset_name: evaluate(ds, model) for ds in shared.retrieval.benchmark_datasets(SIZE)}
        shared.write(OUT/'comparison.json', results)
        shared.write(OUT/'progress.json', dict(phase='complete'))
        shared.seal(OUT)


if __name__ == '__main__':
    main()
