"""Complete frozen Top-5 local scores and audit gate coverage separately from reranking."""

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

from scripts import chapter3_c_local_rerank as first

shared = first.shared
SOURCE = first.OUT
OUT = Path('logs/chapter3_c_rerank_coverage_v1')
GATES = (.01, .02, .03, .05, .10, None)
MATCH_BLOCK = 512
METHODS = ('appearance', 'geometry')


def old_tokens(previous, indices):
    token_cache = torch.empty((len(indices), first.GRID**2, 768), dtype=torch.float16)
    seen = np.zeros(len(indices), bool)
    for f in sorted(previous.glob('tokens_*.pt')):
        entry = torch.load(f, map_location='cpu', weights_only=True)
        rows = np.searchsorted(indices, entry['indices'].numpy())
        if (rows >= len(indices)).any() or not np.array_equal(indices[rows], entry['indices'].numpy()):
            raise ValueError('Old local cache contains a different image')
        if seen[rows].any() or entry['tokens'].dtype != torch.float16:
            raise ValueError('Invalid old local cache')
        token_cache[rows] = entry['tokens']
        seen[rows] = True
    if not seen.all():
        raise ValueError('Old local cache is incomplete')
    return token_cache


@torch.inference_mode()
def complete_scores(model, dataset, folder, previous, candidates, old_selected, evidence):
    query, column = np.nonzero(~old_selected)
    refs = candidates[query, column]
    old_q, old_col = np.nonzero(old_selected)
    old_ids = np.unique(np.concatenate((old_q + dataset.num_references, candidates[old_q, old_col])))
    image_ids = np.unique(np.concatenate((query + dataset.num_references, refs)))
    new_ids = np.setdiff1d(image_ids, old_ids)
    tokens_dir = folder/'tokens'
    tokens_dir.mkdir(exist_ok=True)
    print('COVERAGE', dataset.dataset_name, 'pairs', candidates.size,
          'pairs_to_score', len(query), 'new_images', len(new_ids), flush=True)
    original = old_tokens(previous, old_ids)
    first.OUT = OUT
    new = first.extract(model, dataset, new_ids, tokens_dir)

    def take(ids):
        cached = np.isin(ids, old_ids)
        result = torch.empty((len(ids), first.GRID**2, 768), dtype=torch.float16)
        result[cached] = original[np.searchsorted(old_ids, ids[cached])]
        result[~cached] = new[np.searchsorted(new_ids, ids[~cached])]
        return F.normalize(result.cuda().float(), dim=-1)

    for start in range(0, len(query), MATCH_BLOCK):
        end = min(start+MATCH_BLOCK, len(query))
        block = folder/f'matches_{start:06}.pt'
        if block.exists():
            scores = torch.load(block, map_location='cpu', weights_only=True)
        else:
            samples = []
            for i in range(start, end, first.PAIR_BATCH):
                sl = slice(i, min(i+first.PAIR_BATCH, end))
                samples.append(first.local_scores(take(query[sl] + dataset.num_references),
                                                  take(refs[sl])).cpu())
            scores = torch.cat(samples)
            shared.readout.atomic_save(block, scores)
        if scores.shape != (end-start, 2) or not bool(scores.isfinite().all()):
            raise ValueError('Local pair results are incomplete or invalid')
        evidence[:, query[start:end], column[start:end]] = scores.T.numpy()
        shared.write(OUT/'progress.json', dict(phase='pair_scoring', dataset=dataset.dataset_name,
                                               pairs=end, total=len(query)))
        if start % (MATCH_BLOCK*8) == 0 or end == len(query):
            print('SCORES', dataset.dataset_name, end, len(query), flush=True)
    return evidence


def gate_report(global_scores, evidence, truth, yaw_subset):
    original = truth[:, 0]
    errors = ~original
    results = {}
    for threshold in GATES:
        eligible = np.ones_like(truth) if threshold is None else global_scores[:, :1]-global_scores <= threshold
        active = eligible.sum(axis=1) > 1
        eligible &= active[:, None]
        reachable = errors & (truth & eligible).any(axis=1)
        row = dict(active_queries=int(active.sum()), candidate_pairs=int(eligible.sum()),
                   reachable_errors=int(reachable.sum()), methods={})
        for name, score in zip(METHODS, evidence):
            mixed = np.where(eligible, global_scores + first.WEIGHT*score, -np.inf)
            mixed[~active, 0] = global_scores[~active, 0]
            best = mixed.argmax(axis=1)
            outcome = truth[np.arange(len(best)), best]
            winning_pos = np.where(truth & eligible, score, -np.inf).max(axis=1)
            winning_neg = np.where(~truth & eligible, score, -np.inf).max(axis=1)
            record = dict(correct=int(outcome.sum()), top1_changes=int((best != 0).sum()),
                local_only_wins=int((reachable & (winning_pos > winning_neg)).sum()),
                vs_boq=shared.exact_paired(original.tolist(), outcome.tolist()))
            if len(yaw_subset):
                record['yaw_subset_vs_boq'] = shared.exact_paired(
                    original[yaw_subset].tolist(), outcome[yaw_subset].tolist())
            row['methods'][name] = record
        results['all_top5' if threshold is None else f'{threshold:.2f}'] = row
    return results


def evaluate(dataset, model):
    tag = f'{dataset.dataset_name}_{first.SIZE}'
    previous, folder = SOURCE/tag, OUT/tag
    shared.verify(previous)
    shared.open_contract(folder, dict(source=shared.sha(previous/'completed.json'),
                                     run=shared.sha(OUT/'contract.json')), True)
    if (folder/'completed.json').exists():
        shared.verify(folder)
        return shared.read(folder/'comparison.json')
    with np.load(previous/'scores.npz', allow_pickle=False) as z:
        candidates, global_scores, selected = [z[k] for k in ('candidates','global_scores','selected')]
        evidence = np.stack((z['local_appearance'],z['local_geometry']))
    if shared.read(first.SOURCE/tag/'contract.json')['data'] != shared.retrieval.metadata(dataset):
        raise ValueError('A1+B dataset image paths or ground truth changed')
    report = shared.read(first.SOURCE/tag/'boq.json')
    if not np.array_equal(candidates, np.asarray(report['predictions'])[:, :first.K]):
        raise ValueError('A1+B Top-5 candidate table changed')
    truth = np.asarray([np.isin(row, gt) for row,gt in zip(candidates, dataset.ground_truth)])
    if truth[:, 0].tolist() != report['outcomes']:
        raise ValueError('Baseline R@1 outcomes changed')
    evidence = complete_scores(model, dataset, folder, previous, candidates, selected, evidence)
    subgroup = shared.audit_query_subset() if 'pitts' in tag else []
    gates = gate_report(global_scores, evidence, truth, subgroup)
    earlier = shared.read(previous/'comparison.json')
    for name in METHODS:
        reference = earlier['variants'][name]
        observed = gates['0.02']['methods'][name]
        if (observed['vs_boq'] != reference['vs_boq']
            or observed['local_only_wins'] != reference['reachable_error_local_wins']):
            raise ValueError('Full pass does not reproduce the original 0.02-gate results')
    result = dict(queries=len(truth), errors=int((~truth[:,0]).sum()),
        baseline=int(truth[:,0].sum()), gates=gates, pitts_yaw_queries=len(subgroup))
    np.savez_compressed(folder/'all_scores.npz', candidates=candidates, global_scores=global_scores,
                        appearance=evidence[0], geometry=evidence[1])
    shared.write(folder/'comparison.json', result)
    shared.seal(folder)
    print('EVAL', tag, {gate: {a: m['correct'] for a,m in r['methods'].items()}
                        for gate,r in gates.items()}, flush=True)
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
        if free < first.ALLOCATOR_MIB+512 or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
            raise ValueError(f'Expected configured GPU and sufficient memory, free={free} MiB')
        torch.cuda.set_per_process_memory_fraction(first.ALLOCATOR_MIB * 1024**2 /
            torch.cuda.get_device_properties(0).total_memory, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        shared.verify(SOURCE)
        shared.open_contract(OUT, dict(code=shared.code_hash(Path(__file__)), gates=list(GATES),
            source=shared.sha(SOURCE/'completed.json'), scorer=shared.code_hash(Path(first.__file__)),
            weight=first.WEIGHT, scope='post-hoc gate coverage; no threshold selection'), True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        print(f'GPU ready: {free} MiB free, {temp} C', flush=True)
        model = shared.intervention.build(shared.rules.settings(True), torch.device('cuda'))
        results = {ds.dataset_name: evaluate(ds, model) for ds in shared.retrieval.benchmark_datasets(first.SIZE)}
        shared.write(OUT/'comparison.json', results)
        shared.write(OUT/'progress.json', dict(phase='complete'))
        shared.seal(OUT)


if __name__ == '__main__':
    main()
