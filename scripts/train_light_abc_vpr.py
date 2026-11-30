"""Independent native-cache, single-backward MLGA/SSBI/ICQC experiment.

Run with scripts/run_light_abc_vpr.py. Public benchmarks are never read until
all five arms have completed the preregistered 1536 updates.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.official_boq import load_official
from src.models.light_abc_vpr import LightABCVPR, frozen_readout
from pytorch_metric_learning import losses, miners

CACHE = Path('logs/chapter3_joint_unified_v2/gsv')
SCHEDULE = Path('logs/chapter3_joint_unified_v3/shared/main_schedule/contract.json')
OUT = Path('logs/chapter3_light_abc_v1')
GPU = 'GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'
ARMS = {'a42': ('a', 42), 'ab42': ('ab', 42), 'abc42': ('abc', 42),
        'abc43': ('abc', 43), 'abc44': ('abc', 44)}
SOURCES = ('src/models/light_abc_vpr.py', 'scripts/train_light_abc_vpr.py',
           'scripts/run_light_abc_vpr.py', 'scripts/report_light_abc_vpr.py',
           'src/models/official_boq.py', 'src/slgd_layer_protocol.py')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def tensor_hash(model):
    digest = hashlib.sha256()
    # Match the canonical cache's registered-state iteration order.
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable_signature():
    files = [CACHE/'contract.json', SCHEDULE]
    for grid in (20, 23):
        files.extend((CACHE/str(grid)).glob('*'))
    # Never write inside any historical experiment. Record their source/contracts
    # and checkpoint metadata without reading gigabytes of old weights.
    for version in range(1, 5):
        folder = Path(f'logs/chapter3_joint_unified_v{version}')
        files.extend(x for x in folder.rglob('*') if x.is_file())
    return {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(set(files)) if p.is_file()}


def gps_distance(x):
    x = np.deg2rad(np.asarray(x, np.float64))
    d = np.sin((x[:, None, 0]-x[None, :, 0])/2)**2
    d += np.cos(x[:, None, 0])*np.cos(x[None, :, 0])*np.sin((x[:, None, 1]-x[None, :, 1])/2)**2
    return 12742000.*np.arcsin(np.sqrt(np.clip(d, 0, 1)))


def open_cache(frozen_hash):
    contract = read(CACHE/'contract.json')
    assert contract['train_count'] == 4096 and contract['monitor_count'] == 128
    assert len(set(contract['places'])) == 4224
    assert contract['official_hash'] == frozen_hash, 'Frozen official tensor hash differs from cache'
    banks = {}
    for grid in (20, 23):
        directory = CACHE/str(grid)
        assert read(directory/'progress.json')['cursor'] == 16896
        layers = [np.load(directory/f'l{k}.npy', mmap_mode='r') for k in (10, 12)]
        for array in layers:
            assert array.shape == (16896, 768, grid, grid) and array.dtype == np.float16
            assert not array.flags.writeable
        gps = np.load(directory/'gps.npy', mmap_mode='r')
        assert gps.shape == (16896, 2) and not gps.flags.writeable
        banks[grid] = (layers, gps)
    np.testing.assert_array_equal(banks[20][1], banks[23][1])
    plan = read(SCHEDULE)['batches']
    assert len(plan) == 1536
    for index, row in enumerate(plan):
        assert row['size'] == (20 if index % 4 == 3 else 23)
        assert len(row['places']) == 16 and len(set(row['places'])) == 16
        assert min(row['places']) >= 0 and max(row['places']) < 4096
    return banks, plan


def pack(banks, places, grid):
    ids = (np.asarray(places)[:, None]*4+np.arange(4)[None]).reshape(-1)
    layers, gps = banks[grid]
    maps = tuple(torch.from_numpy(np.array(x[ids], copy=True)).cuda().float() for x in layers)
    labels = torch.from_numpy(np.repeat(places, 4)).cuda()
    positive = labels[:, None].eq(labels[None]) & ~torch.eye(len(ids), dtype=torch.bool, device='cuda')
    negative = labels[:, None].ne(labels[None]) & torch.from_numpy(gps_distance(gps[ids]) >= 50.).cuda()
    return maps, labels, positive, negative


class Objective:
    def __init__(self):
        self.ms = losses.MultiSimilarityLoss(alpha=1., beta=50., base=0.)
        self.miner = miners.MultiSimilarityMiner()

    @staticmethod
    def margin(z, positive, negative):
        similarity = z@z.T
        return similarity.masked_fill(~positive, -torch.inf).max(1).values - similarity.masked_fill(~negative, -torch.inf).max(1).values

    def nondegrade(self, z, reference, positive, negative):
        target = self.margin(reference.detach(), positive, negative)
        margin = self.margin(z, positive, negative)
        valid = positive.any(1) & negative.any(1) & (target > 0)
        return F.relu(target.clamp(max=.04)-margin)[valid].mean() if valid.any() else z.sum()*0.

    def branch(self, z, reference, labels, positive, negative):
        ap, p, an, n = self.miner(z, labels)
        keep = negative[an, n]
        # Near-location negatives are excluded before metric reduction.
        metric = self.ms(z, labels, (ap, p, an[keep], n[keep]))
        sims = z@z.T
        worst = sims.masked_fill(~positive, torch.inf).min(1).values
        rival = sims.masked_fill(~negative, -torch.inf).max(1).values
        valid = positive.any(1) & negative.any(1)
        hardest = F.softplus((rival-worst)[valid]/.04).mean() if valid.any() else z.sum()*0.
        preserve = self.nondegrade(z, reference, positive, negative)
        return metric+.15*hardest+.15*preserve

    def __call__(self, output, reference, labels, positive, negative):
        ab = self.branch(output['z_ab'], reference, labels, positive, negative)
        if output['z_abc'] is None:
            return ab, {'ab': float(ab.detach())}
        abc = self.branch(output['z_abc'], reference, labels, positive, negative)
        protect = self.nondegrade(output['z_abc'], output['z_ab'].detach(), positive, negative)
        return .35*ab+.65*abc+.20*protect, {'ab': float(ab.detach()), 'abc': float(abc.detach()), 'protect': float(protect.detach())}


def create_arm(agg, kind, seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = LightABCVPR(agg, kind).cuda().train()
    groups = []
    for part, rate in ((model.a, 3e-4), (model.b, 6e-4), (model.c, 5e-4)):
        params = list(part.parameters()) if part is not None else []
        if params:
            groups.append(dict(params=params, lr=rate, initial_lr=rate))
    return model, torch.optim.AdamW(groups, weight_decay=1e-3)


def lr_factor(step):
    warmup = math.ceil(.05*1536)
    if step <= warmup:
        return step/warmup
    return .2+.8*.5*(1+math.cos(math.pi*(step-warmup)/(1536-warmup)))


@torch.no_grad()
def zero_start(agg, banks):
    result = {}
    for kind in ('a', 'ab', 'abc'):
        model, _ = create_arm(agg, kind, 42)
        assert model.parameter_counts()['total'] < 300000
        result[kind] = {'parameters': model.parameter_counts()}
        for grid in (20, 23):
            maps = tuple(torch.from_numpy(np.array(x[16384:16386], copy=True)).cuda().float() for x in banks[grid][0])
            reference = frozen_readout(agg, maps[1])
            output = model(maps, agg, return_aux=True)
            errors = {}
            for key in ('z_ab', 'z_abc'):
                z = output[key]
                if z is None: continue
                assert z.shape == (2, 12288)
                torch.testing.assert_close(z.norm(dim=-1), torch.ones(2, device='cuda'), atol=1e-6, rtol=0)
                errors[key] = float((z-reference).abs().max())
                assert errors[key] < 1e-6, (kind, grid, errors)
            assert output['delta'].count_nonzero() == 0
            assert (output['gate'] == 1).all()
            result[kind][str(grid)] = errors
        del model
    torch.cuda.empty_cache()
    return result


@torch.no_grad()
def bounds(output, last):
    delta = output['delta']; gate = output['gate']
    assert torch.isfinite(delta).all() and torch.isfinite(gate).all()
    patch = float((delta.norm(dim=1)/last.norm(dim=1).clamp_min(1e-12)).max())
    image = float((delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1).clamp_min(1e-12)).max())
    assert patch <= .032+2e-7 and image <= .020+2e-7, (patch, image)
    assert gate.min() >= 0 and gate.max() <= 2
    return dict(patch_ratio_max=patch, image_ratio_max=image, gate_mean=float(gate.mean()), gate_std=float(gate.std()))


def gradient_health(model, step):
    grouped = {}
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f'No graph gradient: {name}'
        assert torch.isfinite(parameter.grad).all(), f'Nonfinite gradient: {name}'
        # Aggregate weight+bias by actual layer; do not demand every scalar
        # gradient be nonzero (symmetries can legitimately cancel bias terms).
        key = name.rsplit('.', 1)[0] if name.endswith(('.weight', '.bias')) else name
        grouped[key] = grouped.get(key, 0.)+float(parameter.grad.detach().norm())
    required = ['a.up']
    if model.c is not None: required += ['c.q_adapt_up.0', 'c.q_adapt_up.1', 'c.scale']
    if step >= 2:
        required += [key for key in grouped if key.startswith('a.') or key.startswith('c.')]
        if model.b.spatial: required += ['b.gate_out']
    if step >= 3: required = list(grouped)
    for key in set(required):
        assert grouped[key] > 0, f'Expected bootstrapped layer gradient: step={step}, {key}'
    return grouped


def save_checkpoint(path, models, opts, emas, step):
    payload = dict(step=step, weights={k: v.state_dict() for k, v in models.items()},
                   optimizers={k: v.state_dict() for k, v in opts.items()}, ema_accumulators=emas,
                   ema_decay=.995, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
    temporary = path.with_suffix('.tmp'); torch.save(payload, temporary); temporary.replace(path)


def train(visual, banks, plan, phase, directory, resume=False):
    agg = visual.aggregator
    arms = {k: v for k, v in ARMS.items() if phase != 'smoke' or k in ('a42', 'ab42', 'abc42')}
    pairs = {name: create_arm(agg, *spec) for name, spec in arms.items()}
    models = {k: v[0] for k, v in pairs.items()}; opts = {k: v[1] for k, v in pairs.items()}
    emas = {name: {k: torch.zeros_like(v) for k, v in model.state_dict().items()} for name, model in models.items()}
    start = 0
    checkpoint = directory/'training.pt'
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location='cuda')
        start = state['step']
        for name, model in models.items():
            model.load_state_dict(state['weights'][name]); opts[name].load_state_dict(state['optimizers'][name])
        emas = state['ema_accumulators']; torch.set_rng_state(state['rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    elif checkpoint.exists():
        raise FileExistsError(f'Refusing to overwrite {checkpoint}; use --resume')
    objective = Objective(); total_steps = 3 if phase == 'smoke' else 1536
    health = {}; tick = time.time()
    with (directory/'train.jsonl').open('a', buffering=1) as log:
        for step in range(start+1, total_steps+1):
            begin = time.time(); row = plan[step-1]
            grid = 20 if phase == 'smoke' and step == 3 else row['size']
            maps, labels, positive, negative = pack(banks, row['places'], grid)
            with torch.no_grad(): reference = frozen_readout(agg, maps[1])
            record = dict(step=step, grid=grid, arms={})
            for name, model in models.items():
                optimizer = opts[name]
                for group in optimizer.param_groups:
                    group['lr'] = group['initial_lr']*lr_factor(step)
                optimizer.zero_grad(set_to_none=True)
                output = model(maps, agg, return_aux=True)
                safety = bounds(output, maps[1])
                loss, parts = objective(output, reference, labels, positive, negative)
                assert torch.isfinite(loss)
                if phase == 'smoke' and step == 2 and model.c is not None:
                    # Diagnostic only: no optimizer update / extra backward loop.
                    main = objective.branch(output['z_abc'], reference, labels, positive, negative)
                    gradients = torch.autograd.grad(main, (model.a.up.weight, model.b.gate_out.weight), retain_graph=True)
                    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in gradients)
                    health['C_to_AB_gradient'] = [float(g.norm()) for g in gradients]
                loss.backward()  # Exactly one joint backward and one optimizer step.
                if phase == 'smoke': health[f'{name}_step{step}'] = gradient_health(model, step)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    for key, value in model.state_dict().items(): emas[name][key].mul_(.995).add_(value, alpha=.005)
                record['arms'][name] = dict(loss=float(loss.detach()), grad_norm=float(norm), **parts, **safety)
                del output, loss, parts
            torch.cuda.synchronize()
            record['seconds'] = time.time()-begin
            record['peak_gpu_mib'] = torch.cuda.max_memory_allocated()/1024**2
            log.write(json.dumps(record, allow_nan=False)+'\n')
            if step <= 3 or step % 16 == 0:
                print(json.dumps(dict(step=step, phase=phase, seconds=round(record['seconds'], 2),
                                      elapsed=round(time.time()-tick, 1), losses={k: round(v['loss'], 5) for k, v in record['arms'].items()},
                                      peak_gpu_mib=round(record['peak_gpu_mib']))), flush=True)
            if step % 32 == 0 or step == total_steps:
                save_checkpoint(checkpoint, models, opts, emas, step)
            del maps, reference, positive, negative, labels
    write(directory/'gradient_health.json', health)
    if phase == 'smoke': return models, {}
    ema_models = {}
    for name, model in models.items():
        ema = deepcopy(model).eval()
        ema.load_state_dict({k: v/(1-.995**1536) for k, v in emas[name].items()})
        ema_models[name+'_ema'] = ema
        torch.save(dict(step=1536, online={k: v.cpu() for k, v in model.state_dict().items()},
                        ema={k: v.cpu() for k, v in ema.state_dict().items()}), directory/(name+'_final.pt'))
        model.eval()
    return models, ema_models


@torch.inference_mode()
def retrieve(values, query_ids, gallery_ids, truth):
    rankings = []
    for begin in range(0, len(query_ids), 32):
        query = torch.from_numpy(values[query_ids[begin:begin+32]]).cuda()
        scores = query.new_full((len(query), 20), -torch.inf)
        indices = torch.zeros((len(query), 20), dtype=torch.long, device='cuda')
        for offset in range(0, len(gallery_ids), 512):
            sim = query@torch.from_numpy(values[gallery_ids[offset:offset+512]]).cuda().T
            val, ids = sim.topk(min(20, sim.shape[1]))
            scores, selection = torch.cat((scores, val), 1).topk(20)
            indices = torch.cat((indices, ids+offset), 1).gather(1, selection)
        rankings.append(indices.cpu().numpy())
    top = np.concatenate(rankings)
    hits = np.asarray([[np.isin(row[:k], gt).any() for k in (1, 5, 10, 20)] for row, gt in zip(top, truth)])
    return top, hits


def paired(x, y):
    from scipy.stats import binomtest
    win = int((~x & y).sum()); loss = int((x & ~y).sum())
    return dict(win=win, loss=loss, net=win-loss,
                p_two_sided=float(binomtest(win, win+loss, .5).pvalue) if win+loss else 1.)


def summarize(values, query_ids, gallery_ids, truth, path):
    results = {}; paired_arrays = {}; hits_all = {}
    for name, array in values.items():
        top, hits = retrieve(array, query_ids, gallery_ids, truth)
        hits_all[name] = hits[:, 0]
        paired_arrays[name+'_top20'] = top; paired_arrays[name+'_hits'] = hits
        results[name] = dict(queries=len(query_ids), counts=hits.sum(0).tolist(),
                             recall=(hits.mean(0)*100).tolist())
    flips = {}
    for suffix in ('', '_ema'):
        names = ['boq', 'a42'+suffix, 'ab42'+suffix, 'abc42'+suffix]
        for x, y in zip(names, names[1:]): flips[x+'->'+y] = paired(hits_all[x], hits_all[y])
    for name in hits_all:
        if name != 'boq': flips['boq->'+name] = paired(hits_all['boq'], hits_all[name])
    np.savez_compressed(path.with_suffix('.npz'), query_ids=query_ids, gallery_ids=gallery_ids, **paired_arrays)
    write(path, dict(results=results, paired=flips, ranks=[1, 5, 10, 20]))


@torch.inference_mode()
def gsv_report(visual, banks, models, directory):
    # Full 4224-place galleries, with only the disjoint last 128 places queried.
    # Three other views are evaluated independently against view0 galleries.
    for grid in (23, 20):
        path = directory/'gsv'/f'grid{grid}.json'
        if path.exists(): continue
        values = {k: np.empty((16896, 12288), np.float32) for k in ('boq', *models)}
        for begin in range(0, 16896, 16):
            maps = tuple(torch.from_numpy(np.array(x[begin:begin+16], copy=True)).cuda().float() for x in banks[grid][0])
            values['boq'][begin:begin+16] = frozen_readout(visual.aggregator, maps[1]).cpu().numpy()
            for name, model in models.items(): values[name][begin:begin+16] = model(maps, visual.aggregator).cpu().numpy()
        gallery = np.arange(0, 16896, 4)
        query = (np.arange(4096, 4224)[:, None]*4+np.arange(1, 4)[None]).reshape(-1)
        truth = [[int(x//4)] for x in query]
        path.parent.mkdir(parents=True, exist_ok=True)
        summarize(values, query, gallery, truth, path)
        print(f'GSV report complete: grid={grid}', flush=True)
        del values


@torch.inference_mode()
def public_evaluate(visual, models, directory):
    # This entry point is downstream of the 5-arm final-step checkpoint check.
    checkpoint = torch.load(directory/'training.pt', weights_only=True, map_location='cpu')
    assert checkpoint['step'] == 1536 and set(checkpoint['weights']) == set(ARMS)
    del checkpoint
    from torchvision import transforms
    from torch.utils.data import DataLoader
    from src.dataloaders.valid.pittsburgh import PittsburghDataset
    from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
    from src.slgd_layer_protocol import LayerCapture
    capture = LayerCapture(visual.backbone, (10, 12))
    try:
        for size in (322, 280):
            transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                                            transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
            for name, folder, expected in (('pitts-val', 'pitts30k-val', 7608), ('pitts-test', 'pitts30k-test', 6816), ('msls-val', 'msls-val', 740)):
                path = directory/'evaluation'/f'{name}_{size}.json'
                if path.exists(): continue
                dataset = (MapillarySLSDataset if name == 'msls-val' else PittsburghDataset)(Path('datasets')/folder, transform)
                assert dataset.num_queries == expected
                values = {k: np.empty((len(dataset), 12288), np.float32) for k in ('boq', *models)}
                for index, (images, ids) in enumerate(DataLoader(dataset, batch_size=8, num_workers=4)):
                    layers, _ = capture(images.cuda())
                    values['boq'][ids.numpy()] = frozen_readout(visual.aggregator, layers[12]).cpu().numpy()
                    for arm, model in models.items(): values[arm][ids.numpy()] = model(layers, visual.aggregator).cpu().numpy()
                    if index % 200 == 0: print(f'Eval {name}/{size}: {index*8}/{len(dataset)}', flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                summarize(values, np.arange(dataset.num_references, len(dataset)), np.arange(dataset.num_references), dataset.ground_truth, path)
                del values
                print(f'Evaluation complete: {name}/{size}', flush=True)
    finally:
        capture.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(); os.chdir(ROOT)
    directory = OUT/'smoke' if args.phase == 'smoke' else OUT
    directory.mkdir(parents=True, exist_ok=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU
    assert torch.cuda.is_available(), 'GPU required; no CPU training fallback'
    if torch.cuda.mem_get_info()[0] < 14000*1024**2:
        raise RuntimeError('Need >=14000 MiB free GPU memory before starting')
    torch.cuda.set_per_process_memory_fraction(.86); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False); torch.use_deterministic_algorithms(True)
    with Path('/tmp/chapter3_'+GPU+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = immutable_signature()
        manifest = {name: sha(ROOT/name) for name in SOURCES}
        if args.phase == 'formal':
            smoke = read(OUT/'smoke'/'engineering_acceptance.json')
            assert smoke['passed'] and smoke['sources'] == manifest
        contract = dict(arms=ARMS, phase=args.phase, steps=3 if args.phase == 'smoke' else 1536,
                        training='GSV native frozen mmap L10/L12; single joint backward',
                        schedule_sha=sha(SCHEDULE), cache_contract_sha=sha(CACHE/'contract.json'),
                        sources=manifest, ema_decay=.995, bias_corrected=True,
                        learning_rates=[3e-4, 6e-4, 5e-4], weight_decay=.001, global_clip=1.,
                        warmup_steps=77, lr_final_fraction=.2, shared_scene_projection=True,
                        bootstrap_note='B output learns at step2; its upstream learns at step3 due to two exact-zero heads')
        if (directory/'contract.json').exists(): assert read(directory/'contract.json') == contract
        else: write(directory/'contract.json', contract)
        for name in SOURCES:
            dest = directory/'source'/name; dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists(): dest.write_bytes((ROOT/name).read_bytes())
        visual = load_official('.cache/boq_official_v1', '/home/wt/.cache/torch/hub/facebookresearch_dinov2_main', 'cuda')
        frozen = tensor_hash(visual)
        banks, plan = open_cache(frozen)
        zero = zero_start(visual.aggregator, banks)
        write(directory/'zero_start.json', zero)
        models, ema_models = train(visual, banks, plan, args.phase, directory, args.resume)
        after = tensor_hash(visual)
        assert after == frozen and immutable_signature() == before
        write(directory/'frozen_hash.json', dict(before=frozen, after=after, unchanged=True))
        write(directory/'readonly_audit.json', dict(passed=True, before=before, after=immutable_signature()))
        if args.phase == 'smoke':
            write(directory/'engineering_acceptance.json', dict(passed=True, sources=manifest,
                  checks=['zero start both grids', 'finite/bootstrap gradients', 'radial bounds', 'frozen and historical hashes/metadata'],
                  peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,
                  note='No GSV/public performance threshold; smoke weights discarded'))
            print('ENGINEERING SMOKE PASSED; fresh formal training authorized', flush=True)
            return
        all_models = {**models, **ema_models}
        write(directory/'training_complete.json', dict(step=1536, arms=list(models), fixed_final=True))
        # Public evaluation cannot affect any optimizer update or checkpoint.
        public_evaluate(visual, all_models, directory)
        gsv_report(visual, banks, all_models, directory)
        assert tensor_hash(visual) == frozen and immutable_signature() == before
        from scripts.report_light_abc_vpr import report
        report(directory)


if __name__ == '__main__': main()
