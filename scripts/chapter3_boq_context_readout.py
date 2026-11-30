"""Compare global vs quadrant context in the frozen BoQ value path."""

import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_residual_readout as readout
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.models.chapter3_boq_value_context import BoQValueContext
from src.models.official_boq import native_feature_layout
from src.official_layer_selection import selected_features

OUT = Path('logs/chapter3_boq_context_readout_v2')
CACHE_SOURCE = Path('logs/chapter3_boq_context_readout_v1')
PREVIOUS = Path('logs/chapter3_readout_joint_features_v1')
WIDTH = 64
VALUE_CAP = .025


def boq_state(boq, enhanced, projection):
    x = boq.proj_c(native_feature_layout(enhanced))
    x = boq.norm_input(x.flatten(2).transpose(1,2))
    if len(boq.boqs) != 2:
        raise ValueError('Expected the two official BoQ blocks')
    x, first, _ = boq.boqs[0](x)
    last = boq.boqs[1]
    x = last.encoder(x)
    q = last.queries.repeat(len(x), 1, 1)
    q = last.norm_q(q + last.self_attn(q,q,q)[0])
    second, attention = last.cross_attn(q, x, x, average_attn_weights=False)
    merged = torch.cat((first,last.norm_out(second)), dim=1)
    base = F.normalize(boq.fc(merged.transpose(1,2)).flatten(1), dim=1)
    local = x @ projection
    radius = x.norm(dim=-1).mean(dim=1,keepdim=True)
    return base, torch.cat(tuple(v.flatten(1) for v in (local, attention, first, second, radius)), dim=1)


@torch.inference_mode()
def frozen_forward(model, projection, images):
    descriptors, features = [], []
    for part in images.cuda().split(readout.MICROBATCH):
        layers = selected_features(model, part)
        last = layers[-1]
        _, _, raw_residual = model.neck(layers)
        residual = budget.allocate(last * (1 - 4e-6), raw_residual, torch.ones_like(raw_residual[:,0]))
        target = budget.POLICY['budget_fraction'] * raw_residual.flatten(1).norm(dim=1)
        error = ((residual.flatten(1).norm(dim=1)-target).abs() / target.clamp_min(1e-12)).max()
        if error > 1e-4 or not bool(torch.isfinite(residual).all()):
            raise ValueError('Frozen A1/B budget changed')
        frozen, packed = boq_state(model.visual.aggregator, (last+residual).contiguous(), projection)
        descriptors.append(frozen)
        features.append(packed)
    return torch.cat(descriptors), torch.cat(features)


def heads_for(aggregator):
    torch.manual_seed(readout.SEED)
    glob = BoQValueContext(aggregator, False, WIDTH, VALUE_CAP).cuda()
    region = copy.deepcopy(glob)
    region.spatial = True
    return {'global':glob, 'regional':region}


@torch.inference_mode()
def check_origin(model, projection, training):
    reference = training[0][0][:4]
    for size in (280, 322):
        images = F.interpolate(reference, (size,size), mode='bicubic',
                               align_corners=False, antialias=True)
        official, _ = readout.frozen_forward(model, torch.eye(768,WIDTH,device='cuda'), images)
        frozen, packed = frozen_forward(model, projection, images)
        torch.testing.assert_close(frozen, official, atol=1e-6, rtol=1e-6)
        heads = heads_for(model.visual.aggregator)
        for head in heads.values():
            value, delta = head(frozen, packed)
            torch.testing.assert_close(value, frozen, atol=1e-7, rtol=1e-6)
            if bool(delta.any()):
                raise ValueError('Zero-initialized value branch altered its BoQ descriptor')
        heads['global'].up.weight.normal_(std=.1)
        heads['regional'].load_state_dict(heads['global'].state_dict())
        g, _ = heads['global'](frozen, packed)
        r, _ = heads['regional'](frozen, packed)
        if torch.allclose(g, r):
            raise ValueError('Spatial support did not affect the nonzero value path')


def verified_cache(contract):
    source = read(CACHE_SOURCE/'contract.json')
    comparable = ('a1', 'b_uniform', 'b_limit', 'width', 'train_schedule', 'seed')
    if any(source[k] != contract[k] for k in comparable):
        raise ValueError('Existing training cache belongs to a different run')
    folder = CACHE_SOURCE/'training_cache'
    for i in range(readout.CACHE_BATCHES):
        if i % 16 == 0:
            write(OUT/'progress.json',dict(phase='verifying_cached_batches',
                                           batches=i,total=readout.CACHE_BATCHES))
        marker = read(folder/f'{i:04d}.json')
        if marker != dict(sha256=sha(folder/f'{i:04d}.pt'),batch=i):
            raise ValueError(f'Existing training cache shard {i} failed verification')
    return folder


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != budget.GPU:
        raise ValueError('Expected the established evaluation GPU')
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as shared, OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = int(subprocess.check_output(['nvidia-smi','-i',budget.GPU,'--query-gpu=memory.free',
                                           '--format=csv,noheader,nounits'],text=True).strip())
        if free < 6144 or torch.cuda.device_count() != 1:
            raise ValueError(f'Insufficient shared GPU space: {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.20,0)
        print(f'GPU ready: {free} MiB free; verifying frozen A/B and previous C',flush=True)
        for reference in (budget.ARM,readout.B_REFERENCE,readout.LIMIT_REFERENCE,PREVIOUS):
            verify(reference)
        args = rules.settings(True)
        data,cache,source = rules.context(args)
        schedule = source['config']['schedule'][:readout.CACHE_BATCHES]
        contract = dict(code=code_hash(Path(__file__)),
            model_code=code_hash(ROOT/'src/models/chapter3_boq_value_context.py'),
            shared=code_hash(Path(readout.__file__)), previous=sha(PREVIOUS/'completed.json'),
            a1=sha(budget.ARM/'completed.json'), b_uniform=sha(readout.B_REFERENCE/'completed.json'),
            b_limit=sha(readout.LIMIT_REFERENCE/'completed.json'),
            value_slot_relative_cap=VALUE_CAP, width=WIDTH, train_schedule=schedule,
            train_steps=readout.STEPS, seed=readout.SEED,
            cached_source=sha(CACHE_SOURCE/'contract.json'))
        open_contract(OUT, contract, True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json',dict(phase='loading_frozen_A1'))
        model = intervention.build(args,torch.device('cuda'))
        aggregator = model.visual.aggregator
        if any(p.requires_grad for p in aggregator.parameters()):
            raise ValueError('Original BoQ parameter received a trainable flag')
        d = aggregator.norm_input.normalized_shape[0]
        rng = torch.Generator().manual_seed(readout.SEED)
        projection = torch.linalg.qr(torch.randn(d,WIDTH,generator=rng),mode='reduced').Q.cuda()
        training = PlaceBatches(data,cache['train_indices'],schedule)
        check_origin(model,projection,training)
        print('Both input sizes preserve zero-start BoQ; nonzero spatial path verified',flush=True)
        readout.OUT = OUT
        readout.frozen_forward = frozen_forward
        readout.make_heads = lambda:heads_for(aggregator)
        # The shared runner checks a descriptor norm; the new model's actual
        # capacity constraint is on context values before BoQ normalization.
        readout.CAP = 2.
        folder = verified_cache(contract)
        batch = torch.load(folder/'0000.pt',map_location='cpu',weights_only=True)
        with torch.inference_mode():
            base = batch['base'].cuda()
            packed = batch['local'].cuda()
            for head in heads_for(aggregator).values():
                value, delta = head(base,packed)
                torch.testing.assert_close(value,base,atol=1e-7,rtol=1e-6)
                if bool(delta.any()):
                    raise ValueError('Cached training minibatch did not yield exact zero update')
        print('All training cache shards verified; 64-image batch starts at zero correction',flush=True)
        heads = readout.fit(folder)
        metrics = {}
        for size in (322,280):
            for ds in retrieval.benchmark_datasets(size):
                metrics[f'{ds.dataset_name}_{size}'] = readout.public_benchmark(
                    model,projection,heads,ds,size,args.workers)
        metrics['gsv_development'] = readout.gsv_development(
            model,projection,heads,data,source['config']['plan'],args.workers)
        primary = ('pitts30k-val_322','gsv_development')
        passed = all(metrics[k]['regional_vs'][a]['net'] > 0 for k in primary for a in ('boq','global'))
        passed &= all(metrics['msls-val_322']['regional_vs'][a]['net'] >= 0 for a in ('boq','global'))
        write(OUT/'comparison.json',dict(metrics=metrics,screen_passed=passed,exploratory=True))
        write(OUT/'progress.json',dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
