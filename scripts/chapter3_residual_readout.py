"""Compare original, global, and regional readouts on a frozen A1 plus uniform B."""

import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts import chapter3_warm_residual_rules as rules
from scripts.audit_slgd_hard import PlannedPlaces, collate
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.losses.vpr_losses import VPRLossFunction
from src.models.chapter3_region_readout import ResidualReadout
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features
from src.slgd_hard_protocol import distance_metres
from src.slgd_mid_supervision import gps_filtered_retrieval

OUT = Path('logs/chapter3_residual_readout_v1')
B_REFERENCE = Path('logs/chapter3_region_predictor_cuda_v1')
LIMIT_REFERENCE = Path('logs/chapter3_warm_linear_inference_scale_v1')
ARMS = ('boq', 'global', 'regional')
CACHE_BATCHES = 256
STEPS = 1024
WIDTH = 64
CAP = .01
SEED = 42
MICROBATCH = 4


def atomic_save(path, payload):
    tmp = path.with_name(path.name + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.inference_mode()
def frozen_forward(model, projection, images):
    base_parts, local_parts = [], []
    for part in images.cuda().split(MICROBATCH):
        layers = selected_features(model, part)
        last = layers[-1]
        _, _, raw_residual = model.neck(layers)
        uniform = torch.ones_like(raw_residual[:, 0])
        residual = budget.allocate(last * (1 - 4e-6), raw_residual, uniform)
        target = .8 * raw_residual.flatten(1).norm(dim=1)
        error = ((residual.flatten(1).norm(dim=1) - target).abs()
                 / target.clamp_min(1e-12)).max()
        if error > 1e-4 or not bool(torch.isfinite(residual).all()):
            raise ValueError('Frozen A1/B uniform budget changed')
        base_parts.append(model.readout((last + residual).contiguous()))
        local_parts.append((residual.permute(0, 2, 3, 1) @ projection).permute(0, 3, 1, 2))
    return torch.cat(base_parts), torch.cat(local_parts)


def training_cache(model, projection, dataset, workers):
    folder = OUT/'training_cache'
    folder.mkdir(exist_ok=True)
    cursor = 0
    while (folder/f'{cursor:04d}.json').exists():
        row = read(folder/f'{cursor:04d}.json')
        if row != dict(sha256=sha(folder/f'{cursor:04d}.pt'), batch=cursor):
            raise ValueError('Training cache shard changed')
        cursor += 1
    if cursor == len(dataset):
        return folder
    loader = DataLoader(Subset(dataset, range(cursor, len(dataset))), batch_size=None,
                        num_workers=workers)
    for i, (images, labels, coords) in enumerate(loader, cursor):
        base, local = frozen_forward(model, projection, images)
        path = folder/f'{i:04d}.pt'
        atomic_save(path, dict(base=base.cpu(), local=local.cpu(), labels=labels, coords=coords))
        write(folder/f'{i:04d}.json', dict(sha256=sha(path), batch=i))
        if (i + 1) % 4 == 0:
            write(OUT/'progress.json', dict(phase='frozen_training_cache', batches=i+1, total=len(dataset)))
    return folder


def make_heads():
    torch.manual_seed(SEED)
    head = ResidualReadout(False, WIDTH, CAP)
    spatial = copy.deepcopy(head)
    spatial.spatial = True
    return {'global': head.cuda(), 'regional': spatial.cuda()}


def fit(cache):
    heads = make_heads()
    path = OUT/'readout.pt'
    resume = OUT/'checkpoint.pt'
    if path.exists():
        final = read(OUT/'training_summary.json')
        if final['checkpoint_sha256'] != sha(path):
            raise ValueError('Completed readout checkpoint differs')
        states = torch.load(path, map_location='cpu', weights_only=True)
        for arm, head in heads.items():
            head.load_state_dict(states[arm])
        return {arm: head.eval() for arm, head in heads.items()}
    optimizer = {name: torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.)
                 for name, head in heads.items()}
    digest = sha(OUT/'contract.json')
    start = 0
    trace = {arm: [] for arm in heads}
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['contract'] != digest:
            raise ValueError('Training checkpoint has a different contract')
        start, trace = state['steps'], state['trace']
        for name, head in heads.items():
            head.load_state_dict(state['models'][name])
            optimizer[name].load_state_dict(state['optimizers'][name])
    loss_fn = VPRLossFunction()
    for step in range(start, STEPS):
        batch = torch.load(cache/f'{step % CACHE_BATCHES:04d}.pt', map_location='cpu', weights_only=True)
        base, local, labels = (batch[k].cuda() for k in ('base', 'local', 'labels'))
        for arm, head in heads.items():
            opt = optimizer[arm]
            opt.zero_grad(set_to_none=True)
            value, delta = head(base, local)
            if step == 0 and (float((value-base).abs().max()) > 1e-6 or bool(delta.any())):
                raise ValueError('Readout must begin at its frozen BoQ descriptor')
            loss = gps_filtered_retrieval(loss_fn, value, labels, batch['coords'].numpy())
            if not bool(loss.isfinite()) or float(delta.detach().norm(dim=1).max()) > CAP + 1e-6:
                raise ValueError('Readout norm or training loss check failed')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            trace[arm].append([float(loss.detach()), float(delta.detach().norm(dim=1).mean())])
        if (step + 1) % 16 == 0:
            write(OUT/'progress.json', dict(phase='paired_readout_training', steps=step+1, total=STEPS))
            atomic_save(resume, dict(steps=step+1, trace=trace, contract=digest,
                models={a:h.state_dict() for a,h in heads.items()},
                optimizers={a:o.state_dict() for a,o in optimizer.items()}))
    states = {arm: head.state_dict() for arm, head in heads.items()}
    tmp = path.with_name(path.name + '.tmp')
    torch.save(states, tmp)
    report = dict(steps=STEPS, parameters_per_head=sum(p.numel() for p in heads['global'].parameters()),
                  checkpoint_sha256=sha(tmp), traces=trace)
    write(OUT/'training_summary.json', report)
    tmp.replace(path)
    return {arm: head.eval() for arm, head in heads.items()}


@torch.inference_mode()
def describe(model, projection, heads, images):
    base, local = frozen_forward(model, projection, images)
    results, norms = [base.cpu().numpy()], []
    for head in heads.values():
        desc, delta = head(base, local)
        results.append(desc.cpu().numpy())
        norms.append(delta.norm(dim=1).cpu().numpy())
    return results, np.stack(norms, axis=1)


def pair_results(metrics):
    return dict(counts={a:sum(r['outcomes']) for a,r in metrics.items()},
                recall={a:r.get('recall') for a,r in metrics.items()},
                regional_vs={a:exact_paired(metrics[a]['outcomes'], metrics['regional']['outcomes'])
                             for a in ('boq', 'global')})


def public_benchmark(model, projection, heads, dataset, size, workers):
    tag = f'{dataset.dataset_name}_{size}'
    previous = B_REFERENCE/tag
    old = verify(previous)
    meta = retrieval.metadata(dataset)
    if old['benchmark'] != meta:
        raise ValueError('Public benchmark differs from B reference')
    output = OUT/tag
    open_contract(output, dict(data=meta, run=sha(OUT/'contract.json'), head=sha(OUT/'readout.pt')), True)
    if (output/'completed.json').exists():
        verify(output)
        return read(output/'comparison.json')
    folders = {arm:output/arm for arm in ARMS}
    for folder in folders.values():
        folder.mkdir(exist_ok=True)
    cursor = min(retrieval.load_shards(folder, len(dataset)) for folder in folders.values())
    start = cursor
    parts, updates = [], []
    loader = DataLoader(Subset(dataset, range(cursor, len(dataset))), batch_size=16, num_workers=workers)
    for images, indices in loader:
        if indices.tolist() != list(range(cursor, cursor+len(images))):
            raise ValueError('Public benchmark image order changed')
        result, norms = describe(model, projection, heads, images)
        parts.append(result)
        updates.append(norms)
        cursor += len(images)
        if cursor-start == retrieval.SHARD or cursor == len(dataset):
            norm_array = np.concatenate(updates)
            write(output/f'norms_{start:06d}.json', dict(count=len(norm_array),
                sum=norm_array.sum(axis=0, dtype=np.float64).tolist(), max=norm_array.max(axis=0).tolist()))
            for arm, chunks in zip(ARMS, zip(*parts)):
                array = np.concatenate(chunks)
                retrieval.validate_array(array, cursor-start)
                path, marker = retrieval.paths(folders[arm], start)
                tmp = path.with_name(path.name + '.tmp')
                with tmp.open('wb') as stream:
                    np.save(stream, array, allow_pickle=False)
                tmp.replace(path)
                write(marker, dict(start=start, count=len(array), sha256=sha(path)))
            start, parts, updates = cursor, [], []
            write(OUT/'progress.json', dict(phase='public_benchmark_encoding', dataset=tag,
                                            images=cursor, total=len(dataset)))
    metrics = {}
    for arm in ARMS:
        features = np.empty((len(dataset), 12288), dtype=np.float32)
        if retrieval.load_shards(folders[arm], len(dataset), features) != len(dataset):
            raise ValueError('Missing public benchmark descriptor')
        metrics[arm] = retrieval.cpu_retrieve(features, dataset.num_references, dataset.ground_truth)
        del features
        write(output/f'{arm}.json', metrics[arm])
    result = pair_results(metrics)
    result['boq_vs_archived_B_uniform'] = exact_paired(
        read(previous/'uniform.json')['outcomes'], metrics['boq']['outcomes'])
    result['queries'] = len(metrics['boq']['outcomes'])
    norms = [read(path) for path in sorted(output.glob('norms_*.json'))]
    if sum(x['count'] for x in norms) != len(dataset):
        raise ValueError('Missing readout norm diagnostics')
    result['descriptor_update_mean_l2'] = dict(zip(ARMS[1:], (
        np.array([x['sum'] for x in norms]).sum(axis=0)/len(dataset)).tolist()))
    write(output/'comparison.json', result)
    seal(output)
    print('EVAL',tag,result['counts'],flush=True)
    return result


def gsv_development(model, projection, heads, data, plan, workers):
    output = OUT/'gsv_development'
    open_contract(output, dict(plan=plan, run=sha(OUT/'contract.json'), head=sha(OUT/'readout.pt')), True)
    if (output/'completed.json').exists():
        verify(output)
        return read(output/'comparison.json')
    coordinates = np.empty((plan['rows'], 2), np.float64)
    features = {a:np.empty((plan['rows'], 12288), np.float32) for a in ARMS}
    rows = 0
    loader = DataLoader(PlannedPlaces(data, plan), batch_size=16, num_workers=workers, collate_fn=collate)
    for images, indices, coords in loader:
        idx = indices.numpy()
        if idx.tolist() != list(range(rows, rows+len(idx))):
            raise ValueError('GSV planned population order changed')
        values, _ = describe(model, projection, heads, images)
        coordinates[idx] = coords.numpy()
        for arm, result in zip(ARMS, values):
            features[arm][idx] = result
        rows += len(idx)
        write(OUT/'progress.json', dict(phase='gsv_development_encoding', images=rows, total=plan['rows']))
    if rows != plan['rows']:
        raise ValueError('GSV development population incomplete')
    q, g, positive = (np.asarray(plan[k]) for k in ('query_rows', 'gallery_rows', 'positive_gallery_indices'))
    metrics = {}
    for arm, values in features.items():
        gallery = torch.from_numpy(values[g])
        predictions = []
        for i in range(0, len(q), 64):
            query = q[i:i+64]
            scores = torch.from_numpy(values[query]) @ gallery.T
            allowed = distance_metres(coordinates[query], coordinates[g]) >= 25.
            allowed[np.arange(len(query)), positive[i:i+64]] = True
            scores.masked_fill_(~torch.from_numpy(allowed), -torch.inf)
            predictions.extend(scores.topk(20, dim=1).indices.tolist())
        sorted_matches = np.asarray(predictions) == positive[:, None]
        metrics[arm] = dict(predictions=predictions, outcomes=sorted_matches[:,0].tolist(),
            recall=[float(sorted_matches[:,:k].any(axis=1).mean()) for k in (1, 5, 10, 20)])
        write(output/f'{arm}.json', metrics[arm])
    comparison = pair_results(metrics)
    comparison['queries'] = len(q)
    write(output/'comparison.json', comparison)
    seal(output)
    return comparison


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != budget.GPU:
        raise ValueError('Expected the physical GPU previously used for A/B')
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
        print(f'GPU ready: {free} MiB free; checking historical A/B', flush=True)
        for path in (budget.ARM, B_REFERENCE, LIMIT_REFERENCE):
            verify(path)
        args = rules.settings(True)
        data, cache, source = rules.context(args)
        schedule = source['config']['schedule'][:CACHE_BATCHES]
        plan = source['config']['plan']
        open_contract(OUT, dict(code=code_hash(Path(__file__)),
            related_code={str(p.relative_to(ROOT)):code_hash(p) for p in (
                Path(budget.__file__), Path(intervention.__file__), retrieval.SOURCE,
                ROOT/'src/models/chapter3_region_readout.py')},
            a1=sha(budget.ARM/'completed.json'), b_uniform=sha(B_REFERENCE/'completed.json'),
            b_limit=sha(LIMIT_REFERENCE/'completed.json'), warm=source['warm_seal'],
            train_schedule=schedule, steps=STEPS, width=WIDTH, cap=CAP, seed=SEED), True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json', dict(phase='loading_frozen_A1'))
        model = intervention.build(args, torch.device('cuda'))
        generator = torch.Generator().manual_seed(SEED)
        projection = torch.linalg.qr(torch.randn(768, WIDTH, generator=generator), mode='reduced').Q.cuda()
        training = PlaceBatches(data, cache['train_indices'], schedule)
        folder = training_cache(model, projection, training, args.workers)
        heads = fit(folder)
        metrics = {}
        for size in (322, 280):
            for ds in retrieval.benchmark_datasets(size):
                metrics[f'{ds.dataset_name}_{size}'] = public_benchmark(
                    model, projection, heads, ds, size, args.workers)
        metrics['gsv_development'] = gsv_development(model, projection, heads, data, plan, args.workers)
        main_sets = [metrics['pitts30k-val_322'], metrics['gsv_development']]
        passed = all(r['regional_vs'][a]['net'] > 0 for r in main_sets for a in ('boq', 'global'))
        passed &= all(metrics['msls-val_322']['regional_vs'][a]['net'] >= 0 for a in ('boq', 'global'))
        write(OUT/'comparison.json', dict(metrics=metrics, screen_passed=passed, exploratory=True))
        write(OUT/'progress.json', dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
