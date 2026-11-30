"""Test a training-only common readout direction against image-specific variation."""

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

from scripts import chapter3_readout_displacement as displacement
from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_residual_readout as readout
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.official_adaptation import exact_paired

SOURCE = readout.OUT
OUT = Path('logs/chapter3_readout_direction_v1')
ARMS = ('global', 'regional')
METHODS = ('original', 'common_only', 'centered')
LENGTH = .01
CALIBRATION = tuple(range(0, readout.CACHE_BATCHES, 8))


def remove_parallel(vector, base):
    return vector - ((vector * base).sum(dim=1, keepdim=True)
                     / base.square().sum(dim=1, keepdim=True)) * base


@torch.inference_mode()
def calibrate():
    path = OUT/'training_direction.pt'
    record = OUT/'training_direction.json'
    if path.exists():
        if sha(path) != read(record)['sha256']:
            raise ValueError('Calibration artifact changed')
        return {arm:value.cuda() for arm,value in
                torch.load(path, weights_only=True, map_location='cpu').items()}
    heads = readout.make_heads()
    state = torch.load(SOURCE/'readout.pt', weights_only=True, map_location='cpu')
    for name, head in heads.items():
        head.load_state_dict(state[name])
        head.eval()
    accum = {a:torch.zeros(12288, dtype=torch.float64, device='cuda') for a in ARMS}
    count = 0
    cache = SOURCE/'training_cache'
    hashes = []
    for index in CALIBRATION:
        shard = cache/f'{index:04d}.pt'
        digest = sha(shard)
        if read(cache/f'{index:04d}.json') != dict(sha256=digest, batch=index):
            raise ValueError('Training calibration cache shard changed')
        hashes.append(digest)
        data = torch.load(shard, weights_only=True, map_location='cpu')
        base, local = data['base'].cuda(), data['local'].cuda()
        for arm, head in heads.items():
            desc, _ = head(base, local)
            direction = remove_parallel(desc, base)
            length = direction.norm(dim=1)
            if bool((length < 1e-5).any()):
                raise ValueError('Training calibration encountered a degenerate readout tangent')
            accum[arm] += (direction / length[:, None]).sum(dim=0, dtype=torch.float64)
        count += len(base)
        write(OUT/'progress.json', dict(phase='training_cache_calibration', images=count))
    common = {a:(x/count).float() for a,x in accum.items()}
    tmp = path.with_name(path.name+'.tmp')
    torch.save({a:x.cpu() for a,x in common.items()}, tmp)
    write(record, dict(sha256=sha(tmp), images=count, training_batches=list(CALIBRATION),
                      cache_sha256=hashes, mean_direction_norm={a:float(x.norm()) for a,x in common.items()}))
    tmp.replace(path)
    return common


def compose(base, archived, mean, destination, variant):
    cosine = 1 - LENGTH**2/2
    sine = math.sqrt(1 - cosine**2)
    max_error = 0.
    for x,y,out in zip(base.split(256), archived.split(256), destination.split(256)):
        original = F.normalize(remove_parallel(y, x), dim=1)
        if variant == 'common_only':
            tangent = remove_parallel(mean[None], x)
        elif variant == 'centered':
            tangent = remove_parallel(original-mean[None], x)
        else:
            tangent = original
        if bool((tangent.norm(dim=1) < 1e-5).any()):
            raise ValueError('Degenerate direction in magnitude-matched comparison')
        out.copy_(F.normalize(cosine*x + sine*F.normalize(tangent, dim=1), dim=1))
        max_error = max(max_error, float(((out-x).norm(dim=1)-LENGTH).abs().max()))
    if max_error > 2e-6:
        raise ValueError(f'Matched descriptor norm error: {max_error}')
    return max_error


@torch.inference_mode()
def evaluate(dataset, size, common):
    tag = f'{dataset.dataset_name}_{size}'
    path = SOURCE/tag
    reference = verify(path)
    if reference['data'] != retrieval.metadata(dataset):
        raise ValueError('Benchmark population differs')
    folder = OUT/tag
    open_contract(folder, dict(parent=sha(OUT/'contract.json'), source=sha(path/'completed.json'),
                               calibration=sha(OUT/'training_direction.pt')), True)
    if (folder/'completed.json').is_file():
        verify(folder)
        return read(folder/'comparison.json')
    base = displacement.arm_output(path, 'boq', len(dataset))
    destination = torch.empty_like(base)
    outcomes = {'boq':displacement.search(base, dataset)}
    old = read(path/'boq.json')
    baseline = exact_paired(old['outcomes'], outcomes['boq']['outcomes'])
    norms = {}
    for arm in ARMS:
        archived = displacement.arm_output(path, arm, len(dataset))
        for method in METHODS:
            label = f'{arm}_{method}'
            write(OUT/'progress.json', dict(phase='matched_cuda_search', dataset=tag, variant=label))
            norms[label] = compose(base, archived, common[arm], destination, method)
            outcomes[label] = displacement.search(destination, dataset)
            write(folder/f'{label}.json', outcomes[label])
            print('EVAL',tag,label,outcomes[label]['correct'],flush=True)
        del archived
    pairs = {}
    for arm in ARMS:
        for a,b in (('boq', f'{arm}_centered'),(f'{arm}_original', f'{arm}_centered'),
                    (f'{arm}_common_only', f'{arm}_centered')):
            pairs[f'{b}_vs_{a}'] = exact_paired(outcomes[a]['outcomes'],outcomes[b]['outcomes'])
    pairs['regional_centered_vs_global_centered'] = exact_paired(
        outcomes['global_centered']['outcomes'],outcomes['regional_centered']['outcomes'])
    result = dict(counts={a:x['correct'] for a,x in outcomes.items()}, comparisons=pairs,
                  queries=len(old['outcomes']), baseline=baseline, norm_errors=norms)
    write(folder/'comparison.json', result)
    seal(folder)
    return result


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != budget.GPU or torch.cuda.device_count() != 1:
        raise ValueError('Expected exactly the established physical GPU')
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = int(subprocess.check_output(['nvidia-smi','-i',budget.GPU,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True).strip())
        if free < 6144:
            raise ValueError(f'Not enough memory for cached descriptor search: {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.20,0)
        verify(SOURCE)
        if sha(SOURCE/'readout.pt') != read(SOURCE/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Readout weights changed')
        open_contract(OUT,dict(source=sha(SOURCE/'completed.json'), code=code_hash(Path(__file__)),
            displacement=code_hash(Path(displacement.__file__)), length=LENGTH,
            calibration=list(CALIBRATION), methods=list(METHODS)), True)
        if (OUT/'completed.json').is_file():
            verify(OUT)
            return
        common = calibrate()
        result = {f'{ds.dataset_name}_{size}':evaluate(ds,size,common)
                  for size in (322,280) for ds in retrieval.benchmark_datasets(size)}
        write(OUT/'comparison.json',dict(metrics=result, exploratory=True))
        write(OUT/'progress.json',dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
