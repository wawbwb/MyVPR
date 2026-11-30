"""Compare spatial and global readouts of joint L12 and bounded residual tokens."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_residual_readout as readout
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features

PREVIOUS = readout.OUT
OUT = Path('logs/chapter3_readout_joint_features_v1')
HALF_WIDTH = 32


def stream_scale(tokens):
    return tokens / tokens.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)


@torch.inference_mode()
def frozen_forward(model, projection, images):
    base_parts, local_parts = [], []
    for part in images.cuda().split(readout.MICROBATCH):
        layers = selected_features(model, part)
        last = layers[-1]
        _, _, raw_residual = model.neck(layers)
        residual = budget.allocate(last * (1 - 4e-6), raw_residual, torch.ones_like(raw_residual[:, 0]))
        target = budget.POLICY['budget_fraction'] * raw_residual.flatten(1).norm(dim=1)
        error = ((residual.flatten(1).norm(dim=1)-target).abs() / target.clamp_min(1e-12)).max()
        if error > 1e-4 or not bool(torch.isfinite(residual).all()):
            raise ValueError('Frozen A1/B budget changed')
        base_parts.append(model.readout((last + residual).contiguous()))
        local_residual = residual.permute(0, 2, 3, 1) @ projection[:, :HALF_WIDTH]
        local_content = last.permute(0, 2, 3, 1) @ projection[:, HALF_WIDTH:]
        local_content = local_content - local_content.mean((1, 2), keepdim=True)
        joint = torch.cat((stream_scale(local_residual), stream_scale(local_content)), dim=-1)
        if not bool(torch.isfinite(joint).all()) or joint.shape[-1] != readout.WIDTH:
            raise ValueError('Joint readout token shape or scale changed')
        local_parts.append(joint.permute(0, 3, 1, 2).contiguous())
    return torch.cat(base_parts), torch.cat(local_parts)


@torch.inference_mode()
def check_frozen_base(model, projection, dataset):
    source_frames = dataset[0][0][:4]
    for size in (280, 322):
        frames = torch.nn.functional.interpolate(source_frames, (size, size), mode='bicubic',
                                                  align_corners=False, antialias=True)
        previous, _ = readout.frozen_forward(model, projection, frames)
        current, local = frozen_forward(model, projection, frames)
        torch.testing.assert_close(previous, current, atol=1e-7, rtol=1e-6)
        for part in local.split(HALF_WIDTH, dim=1):
            torch.testing.assert_close(part.square().mean((1,2,3)), torch.ones_like(current[:,0]),
                                       atol=1e-5, rtol=1e-5)


def historical_pairs(tag):
    current = OUT/tag
    earlier = PREVIOUS/tag
    verify(earlier)
    result = {}
    for arm in ('boq', 'global', 'regional'):
        old = read(earlier/f'{arm}.json')['outcomes']
        new = read(current/f'{arm}.json')['outcomes']
        result[arm] = exact_paired(old, new)
    return result


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != budget.GPU:
        raise ValueError('Expected the established physical GPU')
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as shared, OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = int(subprocess.check_output(['nvidia-smi','-i',budget.GPU,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True).strip())
        if free < 6144 or torch.cuda.device_count() != 1:
            raise ValueError(f'Insufficient shared GPU space: {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.20, 0)
        print(f'GPU ready: {free} MiB free; checking frozen A/B and earlier C', flush=True)
        prior = verify(PREVIOUS)
        for path in (budget.ARM, readout.B_REFERENCE, readout.LIMIT_REFERENCE):
            verify(path)
        args = rules.settings(True)
        data, cache, source = rules.context(args)
        schedule = source['config']['schedule'][:readout.CACHE_BATCHES]
        fields = dict(a1=sha(budget.ARM/'completed.json'), b_uniform=sha(readout.B_REFERENCE/'completed.json'),
            b_limit=sha(readout.LIMIT_REFERENCE/'completed.json'), warm=source['warm_seal'],
            train_schedule=schedule, width=readout.WIDTH, cap=readout.CAP,
            seed=readout.SEED, steps=readout.STEPS)
        if any(prior.get(k) != v for k, v in fields.items()):
            raise ValueError('Joint readout and residual-only reference settings differ')
        open_contract(OUT, dict(**fields, code=code_hash(Path(__file__)),
            shared_runner=code_hash(Path(readout.__file__)), previous=sha(PREVIOUS/'completed.json'),
            layout='32 residual + 32 spatially centered L12; orthogonal projection and per-image RMS'), True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json', dict(phase='loading_frozen_A1'))
        model = intervention.build(args, torch.device('cuda'))
        generator = torch.Generator().manual_seed(readout.SEED)
        projection = torch.linalg.qr(torch.randn(768, readout.WIDTH, generator=generator), mode='reduced').Q.cuda()
        training = PlaceBatches(data, cache['train_indices'], schedule)
        check_frozen_base(model, projection, training)
        print('Frozen BoQ reproduced at both sizes; joint feature split is 32+32', flush=True)
        readout.OUT = OUT
        readout.frozen_forward = frozen_forward
        folder = readout.training_cache(model, projection, training, args.workers)
        heads = readout.fit(folder)
        results = {}
        for size in (322, 280):
            for dataset in retrieval.benchmark_datasets(size):
                tag = f'{dataset.dataset_name}_{size}'
                results[tag] = readout.public_benchmark(model, projection, heads, dataset, size, args.workers)
        results['gsv_development'] = readout.gsv_development(
            model, projection, heads, data, source['config']['plan'], args.workers)
        paired = {tag:historical_pairs(tag) for tag in results}
        primary = ('pitts30k-val_322', 'gsv_development')
        passed = all(results[k]['regional_vs'][a]['net'] > 0 for k in primary for a in ('boq', 'global'))
        passed &= all(results['msls-val_322']['regional_vs'][a]['net'] >= 0 for a in ('boq', 'global'))
        write(OUT/'comparison.json', dict(metrics=results, vs_residual_only=paired,
                                          screen_passed=passed, exploratory=True))
        write(OUT/'progress.json', dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
