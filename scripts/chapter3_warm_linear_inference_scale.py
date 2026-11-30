"""Calibrate a frozen linear residual on GSV and test inference-only scaling."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from scripts import chapter3_warm_matched_linear as matched
from scripts import chapter3_warm_residual_rules as rules
from scripts.chapter3_resume_cpu_eval import SOURCE as EVALUATOR, evaluate
from scripts.conv_residual_ablation import forward_batch
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.official_adaptation import exact_paired

OUT = Path('logs/chapter3_warm_linear_inference_scale_v1')
LINEAR = matched.OUT / 'attempt_03/full_linear'
FIXED = rules.OUT / 'train_fixed'
POLICY = dict(calibration_batches=16, relative_tolerance=.05)


@torch.inference_mode()
def measure(model, loader):
    values = torch.cat([forward_batch(model, images)[3].cpu() for images, _, _ in loader])
    mean = float(values.mean())
    if not math.isfinite(mean) or mean <= 0:
        raise ValueError('Invalid calibration residual amplitude')
    return mean, values.numel()


def calibrate(args, data, cache, schedule):
    path = OUT / 'calibration.json'
    if path.exists():
        record = read(path)
        if record['contract_sha256'] != sha(OUT / 'contract.json'):
            raise ValueError('Calibration belongs to a different experiment')
        return record
    write(OUT / 'progress.json', dict(phase='gsv_calibration'))
    loader = DataLoader(PlaceBatches(data, cache['train_indices'], schedule),
                        batch_size=None, num_workers=args.workers)
    model = matched.load_arm(args, 'fixed', FIXED)
    target, count = measure(model, loader)
    del model
    model = matched.load_arm(args, 'linear', LINEAR)
    raw, linear_count = measure(model, loader)
    multiplier = target / raw
    model.neck.output_scale *= multiplier
    scaled, scaled_count = measure(model, loader)
    if count != linear_count or count != scaled_count or abs(scaled / target - 1.) > 1e-4:
        raise ValueError('Scaled residual does not reproduce the GSV target')
    record = dict(contract_sha256=sha(OUT / 'contract.json'), images=count,
                  fixed=target, unscaled=raw, rescaled=scaled, multiplier=multiplier)
    write(path, record)
    print(f'GSV calibration: {raw:.6%} -> {scaled:.6%}; fixed {target:.6%}; '
          f'inference multiplier {multiplier:.8f}, {count} images', flush=True)
    return record


def run_evaluation(args, arm, factor):
    folder = OUT / arm
    open_contract(folder, dict(parent_sha256=sha(OUT / 'contract.json'),
                  calibration_sha256=sha(OUT / 'calibration.json'), multiplier=factor), args.resume)
    if (folder / 'completed.json').exists():
        verify(folder)
        return
    write(OUT / 'progress.json', dict(phase='benchmark', arm=arm, output=str(folder)))
    model = matched.load_arm(args, 'linear', LINEAR)
    model.neck.output_scale *= factor
    audit = folder / 'amplitude_audit.json'
    if not audit.exists():
        write(audit, matched.audit_amplitude(model, args.workers))
    evaluate(SimpleNamespace(root=args.reference, workers=args.workers), model, folder, True)
    write(folder / 'progress.json', dict(phase='complete'))
    seal(folder)


def report(calibration, fixed_audit):
    audits = {arm: read(OUT / arm / 'amplitude_audit.json') for arm in ('rescaled', 'unscaled')}
    audits['fixed'] = fixed_audit
    tables = {}
    for tag, roles in fixed_audit.items():
        cells = {arm: read(path / f'{tag}.json') for arm, path in
                 dict(rescaled=OUT / 'rescaled', unscaled=OUT / 'unscaled', fixed=FIXED).items()}
        identities = [{k: v for k, v in cell['evaluation_identity'].items()
                       if k != 'parameters_sha256'} for cell in cells.values()]
        if any(identity != identities[0] for identity in identities):
            raise ValueError('Benchmark identities or retrieval settings differ')
        if (cells['unscaled']['evaluation_identity']['parameters_sha256']
                != cells['rescaled']['evaluation_identity']['parameters_sha256']):
            raise ValueError('Inference arms must have identical checkpoint weights')
        amplitudes = {role: {arm: audit[tag][role] for arm, audit in audits.items()} for role in roles}
        errors = {role: row['rescaled']['mean'] / row['fixed']['mean'] - 1.
                  for role, row in amplitudes.items()}
        tables[tag] = dict(queries=cells['fixed']['queries'], amplitude=amplitudes,
            rescaled_relative_error=errors,
            within_benchmark_sample_tolerance=all(abs(e) <= POLICY['relative_tolerance']
                                                  for e in errors.values()),
            correct={arm: row['correct'] for arm, row in cells.items()},
            recall={arm: row['recall'] for arm, row in cells.items()},
            rescaled_vs_unscaled=exact_paired(cells['unscaled']['outcomes'], cells['rescaled']['outcomes']),
            fixed_vs_rescaled=exact_paired(cells['rescaled']['outcomes'], cells['fixed']['outcomes']),
            fixed_vs_unscaled=exact_paired(cells['unscaled']['outcomes'], cells['fixed']['outcomes']))
    write(OUT / 'comparison.json', dict(calibration=calibration, metrics=tables, exploratory=True))
    write(OUT / 'progress.json', dict(phase='complete'))
    seal(OUT)


def run(resume):
    args = rules.settings(resume)
    print('Verifying checkpoint provenance and GSV calibration inputs', flush=True)
    linear_contract, fixed_contract = verify(LINEAR), verify(FIXED)
    old_audit = matched.OUT / 'evaluation'
    fixed_seal = sha(FIXED / 'completed.json')
    if verify(old_audit)['fixed'] != fixed_seal:
        raise ValueError('Fixed benchmark amplitude audit has different checkpoint provenance')
    data, cache, source = rules.context(args)
    if (linear_contract['cell'] != 'linear' or fixed_contract['cell'] != 'fixed'
            or fixed_contract['source'] != source
            or any(linear_contract['source'].get(k) != v for k, v in source.items())
            or linear_contract['schedule'] != fixed_contract['schedule']
            or fixed_contract['schedule'] != source['config']['schedule']):
        raise ValueError('Source training settings differ')
    schedule = fixed_contract['schedule'][-POLICY['calibration_batches']:]
    open_contract(OUT, dict(study=code_hash(Path(__file__)), evaluator=code_hash(EVALUATOR),
        helper=code_hash(Path(matched.__file__)), linear=sha(LINEAR / 'completed.json'),
        fixed=fixed_seal, fixed_audit=sha(old_audit / 'completed.json'),
        calibration_schedule=schedule, policy=POLICY), args.resume)
    if (OUT / 'completed.json').exists():
        verify(OUT)
        return
    calibration = calibrate(args, data, cache, schedule)
    run_evaluation(args, 'rescaled', calibration['multiplier'])
    run_evaluation(args, 'unscaled', 1.)
    report(calibration, read(old_audit / 'amplitude_audit.json')['fixed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    opts = parser.parse_args()
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != matched.GPU:
        raise ValueError('Expose only the selected physical GPU by its UUID')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = subprocess.check_output(['nvidia-smi', '-i', matched.GPU,
            '--query-gpu=index,pci.bus_id,power.limit', '--format=csv,noheader'], text=True).strip()
        if info.split(',')[1].strip().lower() != '00000000:02:00.0':
            raise ValueError('Selected GPU PCI address differs')
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Expected exactly one visible CUDA device')
        torch.cuda.set_per_process_memory_fraction(.50, 0)
        print(f'CUDA ready (index, PCI, current power limit): {info}', flush=True)
        run(opts.resume)


if __name__ == '__main__':
    main()
