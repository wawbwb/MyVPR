"""Compare fixed tanh against a linear residual matched on training amplitude."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_warm_residual_rules as rules
from scripts.chapter3_resume_cpu_eval import BENCHMARK, benchmark_datasets, evaluate
from scripts.conv_official_diagnosis import load_parameters
from scripts.conv_residual_ablation import forward_batch
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import code_hash, parameter_hash, read, seal, sha, verify, write
from src.official_adaptation import exact_paired

OUT = Path('logs/chapter3_warm_matched_linear_v1')
GPU = 'GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'
POLICY = dict(tail_steps=128, relative_tolerance=.05, max_attempts=4, sample_per_role=64)


def tail_amplitude(summary):
    rows = summary['rows'][-POLICY['tail_steps']:]
    if len(rows) != POLICY['tail_steps']:
        raise ValueError('Missing late-training residual observations')
    amplitude = statistics.mean(row['relative_residual_mean'] for row in rows)
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError('Invalid training amplitude')
    return amplitude


def next_coefficient(attempts, target):
    last = attempts[-1]
    coefficient, amplitude = last['coefficient'], last['amplitude']
    slope = 1.
    if len(attempts) > 1:
        previous = attempts[-2]
        slope = math.log(amplitude / previous['amplitude']) / math.log(
            coefficient / previous['coefficient'])
        slope = min(2., max(.35, slope))
    log_step = math.log(target / amplitude) / slope
    return coefficient * math.exp(min(math.log(3), max(-math.log(3), log_step)))


def train_controls(args, data, cache, source, linear, target):
    original = rules.OUT
    attempts = []
    try:
        for i in range(1, POLICY['max_attempts'] + 1):
            coefficient = (next_coefficient(attempts, target) if attempts else
                           linear['coefficient'] * (target / linear['amplitude']))
            rules.OUT = OUT / f'attempt_{i:02}'
            output = rules.OUT / 'full_linear'
            # The historical runner trains the full schedule for this stage.
            # Its evaluation is invoked separately after training-only selection.
            write(OUT / 'progress.json', dict(phase='training', attempt=i,
                  output=str(output), coefficient=coefficient, target=target))
            print(f'Attempt {i}: linear coefficient multiplier={coefficient:.8f}', flush=True)
            rules.train(args, data, cache, source, 'full', 'linear', coefficient)
            verify(output)
            amplitude = tail_amplitude(read(output / 'summary.json'))
            attempts.append(dict(output=str(output), amplitude=amplitude, coefficient=coefficient,
                                 relative_error=abs(amplitude / target - 1.)))
            print(f'Attempt {i}: actual amplitude={amplitude:.6%}, target={target:.6%}', flush=True)
            if attempts[-1]['relative_error'] <= POLICY['relative_tolerance']:
                break
    finally:
        rules.OUT = original
    return attempts


def load_arm(args, arm, directory):
    contract = verify(directory)
    model, _ = rules.build(args)
    rules.configure(model, arm, contract['constant'])
    state = load_parameters(model, directory / 'last.pt')
    if state['contract_sha256'] != sha(directory / 'contract.json'):
        raise ValueError('Checkpoint and training contract differ')
    if parameter_hash(model) != read(directory / 'summary.json')['final_parameter_sha256']:
        raise ValueError('Checkpoint parameters differ from sealed summary')
    return model.eval()


@torch.inference_mode()
def audit_amplitude(model, workers):
    result = {}
    for size in BENCHMARK['eval_sizes']:
        for dataset in benchmark_datasets(size):
            tag = f'{dataset.dataset_name}_{size}'
            result[tag] = {}
            ranges = dict(references=(0, dataset.num_references),
                          queries=(dataset.num_references, len(dataset)))
            for role, (start, end) in ranges.items():
                count = min(POLICY['sample_per_role'], end - start)
                indices = [start + (2*i + 1) * (end - start) // (2*count) for i in range(count)]
                batches = DataLoader(Subset(dataset, indices), batch_size=16, num_workers=workers)
                values = torch.cat([forward_batch(model, images)[3].cpu() for images, _ in batches])
                if not bool(torch.isfinite(values).all()):
                    raise ValueError('Nonfinite benchmark residual amplitude')
                result[tag][role] = dict(n=count, mean=float(values.mean()),
                                          p95=float(values.quantile(.95)), max=float(values.max()))
    return result


def compare(args, directory, linear, fixed):
    report = OUT / 'evaluation'
    open_contract(report, dict(matched_linear=sha(directory / 'completed.json'),
                  original_linear=sha(linear / 'completed.json'),
                  fixed=sha(fixed / 'completed.json')), args.resume)
    fixed_model = load_arm(args, 'fixed', fixed)
    fixed_audit = audit_amplitude(fixed_model, args.workers)
    del fixed_model
    model = load_arm(args, 'linear', directory)
    linear_audit = audit_amplitude(model, args.workers)
    write(report / 'amplitude_audit.json', dict(linear=linear_audit, fixed=fixed_audit,
          images_per_role=POLICY['sample_per_role']))
    evaluate(SimpleNamespace(root=args.reference, workers=args.workers), model, report, True)
    tables = {}
    for tag in fixed_audit:
        cells = {key: read(path / f'{tag}.json') for key, path in
                 dict(matched_linear=report, original_linear=linear, fixed=fixed).items()}
        identities = [{k: v for k, v in row['evaluation_identity'].items()
                       if k != 'parameters_sha256'} for row in cells.values()]
        if any(identity != identities[0] for identity in identities):
            raise ValueError('Benchmarks or retrieval backend differ')
        tables[tag] = dict(
            correct={key: row['correct'] for key, row in cells.items()},
            recall={key: row['recall'] for key, row in cells.items()},
            queries=cells['fixed']['queries'],
            fixed_vs_matched=exact_paired(cells['matched_linear']['outcomes'], cells['fixed']['outcomes']),
            matched_vs_original=exact_paired(cells['original_linear']['outcomes'],
                                            cells['matched_linear']['outcomes']),
            sample_amplitude={role: dict(linear=linear_audit[tag][role], fixed=fixed_audit[tag][role])
                              for role in fixed_audit[tag]},
        )
    seal(report)
    return tables


def run(resume):
    args = rules.settings(resume)
    print('Verifying previous runs and matched training inputs', flush=True)
    old = rules.OUT
    linear, fixed = (old / f'train_{arm}' for arm in ('linear', 'fixed'))
    linear_contract, fixed_contract = verify(linear), verify(fixed)
    data, cache, source = rules.context(args)
    for contract, arm in ((linear_contract, 'linear'), (fixed_contract, 'fixed')):
        if (contract['source'] != source or contract['schedule'] != source['config']['schedule']
                or contract['stage'] != 'train' or contract['cell'] != arm):
            raise ValueError('Historical training settings differ')
    if linear_contract['constant'] != fixed_contract['constant']:
        raise ValueError('Historical coefficients differ')
    initial = dict(coefficient=linear_contract['constant'],
                   amplitude=tail_amplitude(read(linear / 'summary.json')))
    target = tail_amplitude(read(fixed / 'summary.json'))
    source = dict(source, matched_study=code_hash(Path(__file__)),
                  linear_seal=sha(linear / 'completed.json'), fixed_seal=sha(fixed / 'completed.json'),
                  policy=POLICY)
    open_contract(OUT, dict(source=source, initial=initial, target=target), resume)
    if (OUT / 'completed.json').exists():
        verify(OUT)
        return
    attempts = train_controls(args, data, cache, source, initial, target)
    chosen = min(attempts, key=lambda row: row['relative_error'])
    matched = chosen['relative_error'] <= POLICY['relative_tolerance']
    write(OUT / 'selection.json', dict(attempts=attempts, chosen=chosen, target=target,
          within_training_tolerance=matched,
          selection_inputs='GSV training only; last 128 steps'))
    write(OUT / 'progress.json', dict(phase='evaluation', output=str(OUT / 'evaluation'),
          within_training_tolerance=matched))
    tables = compare(args, Path(chosen['output']), linear, fixed)
    write(OUT / 'comparison.json', dict(metrics=tables, within_training_tolerance=matched,
                                      exploratory=True))
    write(OUT / 'progress.json', dict(phase='complete', within_training_tolerance=matched))
    seal(OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    opts = parser.parse_args()
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU:
        raise ValueError('Expose only the selected physical GPU by its UUID')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = subprocess.check_output(['nvidia-smi', '-i', GPU,
            '--query-gpu=index,pci.bus_id,power.limit', '--format=csv,noheader'], text=True).strip()
        if info.split(',')[1].strip().lower() != '00000000:02:00.0':
            raise ValueError('Selected GPU PCI address differs')
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Expected exactly one visible CUDA device')
        torch.cuda.set_per_process_memory_fraction(.65, 0)
        probe = torch.ones((64, 64), device='cuda')
        if (probe @ probe).sum().item() != 64**3:
            raise ValueError('CUDA probe failed')
        print(f'CUDA ready (index, PCI, current power limit): {info}', flush=True)
        run(opts.resume)


if __name__ == '__main__':
    main()
