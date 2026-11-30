"""Compare matched descriptor-space displacements from sealed C readout directions."""

import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.official_adaptation import exact_paired

SOURCE = Path('logs/chapter3_residual_readout_v1')
OUT = Path('logs/chapter3_readout_displacement_v1')
LEVELS = (0.005, 0.01, 0.02)


def search(values, dataset):
    db = values[:dataset.num_references]
    query = values[dataset.num_references:]
    predictions = np.concatenate([(q @ db.T).topk(20, dim=1).indices.cpu().numpy()
                                  for q in query.split(64)])
    hits = np.asarray([[np.isin(row[:k], gt).any() for k in retrieval.KS]
                       for row, gt in zip(predictions, dataset.ground_truth)], dtype=bool)
    return dict(correct=int(hits[:, 0].sum()), outcomes=hits[:, 0].tolist(),
                recall=hits.mean(axis=0).tolist())


def arm_output(source, arm, count):
    value = np.empty((count, 12288), dtype=np.float32)
    if retrieval.load_shards(source/arm, count, value) != count:
        raise ValueError(f'Missing archived descriptor shards for {arm}')
    return torch.from_numpy(value).cuda()


def scaled_search(base, direction, stable, destination, length, dataset):
    cosine = 1 - length**2/2
    sine = math.sqrt(1-cosine**2)
    # Copy chunks to keep the only large GPU arrays to the base, direction, and result.
    for x, t, mask, out in zip(base.split(256), direction.split(256), stable.split(256),
                                destination.split(256)):
        candidate = F.normalize(cosine*x + sine*t, dim=1)
        out.copy_(torch.where(mask, candidate, x))
    actual = (destination-base).norm(dim=1)
    error = (actual[stable[:, 0]]-length).abs().max()
    if float(error) > 2e-6:
        raise ValueError(f'Descriptor displacement mismatch: {error}')
    return search(destination, dataset)


@torch.inference_mode()
def measure(dataset):
    tag = f'{dataset.dataset_name}_322'
    source = SOURCE/tag
    ref = verify(source)
    if ref['data'] != retrieval.metadata(dataset):
        raise ValueError('Dataset identity changed')
    output = OUT/tag
    open_contract(output, dict(source=sha(source/'completed.json'), parent=sha(OUT/'contract.json')), True)
    if (output/'completed.json').exists():
        verify(output)
        return read(output/'comparison.json')
    base = arm_output(source, 'boq', len(dataset))
    baseline = search(base, dataset)
    output_arrays = torch.empty_like(base)
    metrics, integrity = {}, {}
    for arm in ('global', 'regional'):
        values = arm_output(source, arm, len(dataset))
        before = (values-base).norm(dim=1)
        tangent_mask = []
        for x, v in zip(base.split(256), values.split(256)):
            v.sub_(x * ((x*v).sum(dim=1, keepdim=True) / x.square().sum(dim=1, keepdim=True)))
            norm = v.norm(dim=1, keepdim=True)
            tangent_mask.append(norm >= 1e-5)
            v.div_(norm.clamp_min(1e-5))
        stable = torch.cat(tangent_mask, dim=0)
        if not bool(stable.any()):
            raise ValueError('No measurable displacement direction')
        integrity[arm] = dict(archived_displacement_mean=float(before.mean()),
                              unstable=int((~stable).sum()))
        metrics[arm] = {}
        for level in LEVELS:
            write(OUT/'progress.json', dict(phase='cuda_search', dataset=tag, arm=arm,
                                            descriptor_l2=level))
            result = scaled_search(base, values, stable, output_arrays, level, dataset)
            metrics[arm][str(level)] = result
            write(output/f'{arm}_{level}.json', result)
            print('EVAL',tag,arm,level,result['correct'],flush=True)
        del values
    rows = {}
    for level in map(str,LEVELS):
        region = metrics['regional'][level]
        glob = metrics['global'][level]
        rows[level] = dict(counts={'boq':baseline['correct'],'global':glob['correct'],
                                  'regional':region['correct']},
            regional_vs_boq=exact_paired(baseline['outcomes'],region['outcomes']),
            regional_vs_global=exact_paired(glob['outcomes'],region['outcomes']))
    result = dict(queries=len(baseline['outcomes']),levels=rows,integrity=integrity,
                  nvidia_vs_cpu_baseline=exact_paired(read(source/'boq.json')['outcomes'],
                                                     baseline['outcomes']))
    write(output/'comparison.json',result)
    seal(output)
    return result


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != budget.GPU or torch.cuda.device_count() != 1:
        raise ValueError('Expected the selected physical GPU')
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free = int(subprocess.check_output(['nvidia-smi','-i',budget.GPU,'--query-gpu=memory.free',
             '--format=csv,noheader,nounits'], text=True).strip())
        if free < 6144:
            raise ValueError(f'6 GiB of initial headroom needed, {free} MiB available')
        torch.cuda.set_per_process_memory_fraction(.20,0)
        verify(SOURCE)
        open_contract(OUT,dict(source=sha(SOURCE/'completed.json'),levels=list(LEVELS),
            code=code_hash(Path(__file__)), gpu=budget.GPU, exploratory=True),True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        print(f'GPU ready: {free} MiB free; descriptor shards will be reused',flush=True)
        write(OUT/'progress.json',dict(phase='loading_archived_descriptors'))
        result={ds.dataset_name:measure(ds) for ds in retrieval.benchmark_datasets(322)}
        write(OUT/'comparison.json',result)
        write(OUT/'progress.json',dict(phase='complete'))
        seal(OUT)


if __name__=='__main__':
    main()
