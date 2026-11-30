"""Matched joint training with a training-only hard-place bank and two losses."""

from copy import deepcopy
import fcntl
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_training as first
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches, tensor_hash
from scripts.train_slgd import code_hash, read, sha, write
from src.models.chapter3_joint import JointAdapter, RawResidual, ResidualControl

OUT = Path('logs/chapter3_joint_v2_hard_rank_seed42')
PREVIOUS = Path('logs/chapter3_joint_v1_steps128_seed42')
SEED, STEPS = 42, 256
FIT_PLACES, DEV_PLACES = 448, 128
WIDTH = 32
ARMS = {'hard_reference': (1., (1e-4, 2.5e-4, 2.5e-4), False),
        'higher_gain': (10., (3e-4, 8e-4, 5e-4), False),
        'protected_rank': (10., (3e-4, 8e-4, 5e-4), True)}


class GainControlledB(ResidualControl):
    def __init__(self, budget, gain):
        super().__init__(budget, first.PATCH_CAP, adaptive=True)
        self.gain = gain

    def forward(self, last, raw):
        return super().forward(last, raw * self.gain)


def make_arms(model, tau):
    torch.manual_seed(SEED)
    a = RawResidual(model.neck)
    c = first.protocol.public.c.SharedRouter(model.visual.aggregator.proj_c.in_channels,
                                             model.visual.aggregator.boqs)
    with torch.no_grad():
        c.scale.fill_(.02)
    b = GainControlledB(tau, 1.)
    del model.neck
    arms, optimizers = {}, {}
    for name, (gain, rates, _) in ARMS.items():
        control = deepcopy(b)
        control.gain = gain
        arm = JointAdapter(deepcopy(a), control, deepcopy(c), cross_layer=True).cuda().requires_grad_(True)
        arms[name] = arm
        groups = [{'params': list(part.parameters()), 'lr': lr}
                  for part, lr in zip((arm.a, arm.b, arm.c), rates)]
        optimizers[name] = torch.optim.AdamW(groups, weight_decay=.001)
    return arms, optimizers


@torch.no_grad()
def cache_features(model, data, indices, places):
    count = len(places) * 4
    directory = OUT/'cache'
    directory.mkdir(exist_ok=True)
    files = [directory/f'layer{layer}.npy' for layer in (8, 10, 12)]
    descriptors = directory/'boq.npy'
    positions = directory/'gps.npy'
    if (directory/'complete.json').is_file():
        return tuple(np.load(p, mmap_mode='r') for p in files), np.load(descriptors), np.load(positions)
    features = tuple(np.lib.format.open_memmap(p, mode='w+', dtype=np.float32, shape=(count, 768, 20, 20))
                     for p in files)
    desc = np.empty((count, 12288), dtype=np.float32)
    coords = np.empty((count, 2), dtype=np.float64)
    schedule = [places[i:i+8] for i in range(0, len(places), 8)]
    loader = DataLoader(PlaceBatches(data, indices, schedule), batch_size=None, num_workers=4)
    capture = first.protocol.public.region.selected_features
    cursor = 0
    for step, (images, ids, gps) in enumerate(loader, 1):
        assert ids[::4].tolist() == schedule[step-1]
        coords[cursor:cursor+len(images)] = gps.numpy()
        for pixels in images.split(2):
            layers = capture(model, pixels.cuda())
            selection = slice(cursor, cursor+len(pixels))
            for bank, layer in zip(features, layers):
                bank[selection] = layer.cpu().numpy()
            desc[selection] = model.readout(layers[-1]).cpu().numpy()
            cursor += len(pixels)
        if step % 16 == 0:
            print('GSV cached', cursor, '/', count, flush=True)
    assert cursor == count
    for bank in features:
        bank.flush()
    np.save(descriptors, desc)
    np.save(positions, coords)
    write(directory/'complete.json', dict(places=len(places), images=count))
    return features, desc, coords


def rows_from_places(places):
    return (np.asarray(places, dtype=np.int64)[:, None]*4 + np.arange(4)).flatten()


def match_batches(ref, gps, begin, count, steps, seed):
    """Pair each sampled anchor with one visually similar, GPS-distant place."""
    rows = rows_from_places(range(begin, begin+count))
    z = torch.from_numpy(ref[rows]).cuda()
    sim = (z @ z.T).reshape(count, 4, count, 4).amax(dim=(1, 3)).cpu().numpy()
    gps = gps[rows]
    min_distance = first.distance_metres(gps, gps).reshape(count, 4, count, 4).min(axis=(1, 3))
    np.fill_diagonal(min_distance, 0.)
    eligible = min_distance >= 50.
    if not (eligible.sum(axis=1) >= 8).all():
        raise ValueError('Hard-negative pool too narrow')
    candidates = np.argsort(-np.where(eligible, sim, -np.inf), axis=1, kind='stable')[:, :8]
    rng = np.random.default_rng(seed)
    schedule = []
    for step in range(steps):
        selected = []
        for anchor in rng.permutation(count):
            if anchor in selected:
                continue
            negatives = candidates[anchor] if step % 3 else candidates[anchor, :3]
            possible = [int(p) for p in negatives if p not in selected]
            if possible:
                selected.extend((int(anchor), int(rng.choice(possible))))
            if len(selected) == WIDTH//4:
                break
        assert len(set(selected)) == WIDTH//4
        schedule.append([p+begin for p in selected])
    return schedule


def take(features, ref, gps, places):
    rows = rows_from_places(places)
    chunks = [torch.from_numpy(np.asarray(layer[rows])).split(2) for layer in features]
    return tuple(zip(*chunks)), torch.from_numpy(ref[rows]).cuda(), gps[rows], torch.as_tensor(
        np.repeat(places, 4), device='cuda')


def margin(z, positive, negative):
    sim = z @ z.T
    pos = sim.masked_fill(~positive, -2.).amax(1)
    neg = sim.masked_fill(~negative, -2.).amax(1)
    return pos-neg


def masks(labels, coords):
    positive = labels[:, None] == labels[None, :]
    positive.fill_diagonal_(False)
    dist = torch.as_tensor(first.distance_metres(coords, coords), device=labels.device)
    negative = (labels[:, None] != labels[None, :]) & (dist >= 25.)
    assert bool(negative.any(1).all())
    return positive, negative


def loss_protected(z, reference, labels, coords, loss_fn):
    p, n = masks(labels, coords)
    old, current = margin(reference, p, n), margin(z, p, n)
    focus = torch.exp(-old.abs()/.08)
    repair = (focus * F.softplus((.025-current)/.035)).sum() / focus.sum().clamp_min(1e-6)
    guarded = (old > 0.) & (old < .16)
    protect = (F.relu(old.clamp(max=.05)-current)*guarded).sum() / (.035 * guarded.sum().clamp_min(1))
    ms = first.gps_filtered_retrieval(loss_fn, z, labels, coords)
    return .35*ms + .4*repair + .55*protect + .75*(z-reference).square().sum(1).mean()


def descriptor_batches(model, arm, chunks):
    return torch.cat([first.readout(model, arm, tuple(x.cuda() for x in f))[0] for f in chunks])


def update(model, name, arm, opt, chunks, ref, coords, labels, loss_fn, verify):
    with torch.no_grad():
        desc = descriptor_batches(model, arm, chunks)
    desc.requires_grad_(True)
    loss_fn_arm = loss_protected if ARMS[name][2] else first.objective
    value = loss_fn_arm(desc, ref, labels, coords, loss_fn)
    if not bool(value.isfinite()):
        raise ValueError('Nonfinite joint loss')
    dz, = torch.autograd.grad(value, desc)
    opt.zero_grad(set_to_none=True)
    bounds = torch.zeros(2, device='cuda')
    for i, (features, grad) in enumerate(zip(chunks, dz.split(2))):
        layers = tuple(x.cuda() for x in features)
        z, delta = first.readout(model, arm, layers)
        if verify and i == 0:
            torch.testing.assert_close(z, desc[:len(z)], rtol=2e-4, atol=2e-6)
        with torch.no_grad():
            last = layers[-1]
            patch = (delta.norm(dim=1)/last.norm(dim=1).clamp_min(1e-12)).max()
            whole = (first.protocol.norm(delta)/first.protocol.norm(last).clamp_min(1e-12)).max()
            bounds = torch.maximum(bounds, torch.stack((patch, whole)))
        z.backward(grad)
    peak_patch, peak_image = bounds.tolist()
    if peak_patch > first.PATCH_CAP+1e-6 or peak_image > arm.b.budget+1e-6:
        raise ValueError('Exceeded B residual limits')
    norms = [float(torch.nn.utils.clip_grad_norm_(g['params'], 1., error_if_nonfinite=True)) for g in opt.param_groups]
    if verify and min(norms) <= 1e-10:
        raise ValueError(f'First-step missing A, B or C gradient: {norms}')
    opt.step()
    return dict(loss=float(value.detach()), peak_patch=peak_patch, peak_image=peak_image, gradients=norms)


@torch.no_grad()
def development(model, arms, cache, schedule):
    report = {key: [] for key in ('boq', *arms)}
    for places in schedule:
        chunks, ref, coords, labels = take(*cache, places)
        p, n = masks(labels, coords)
        report['boq'].append(margin(ref, p, n).cpu().numpy())
        for name, arm in arms.items():
            z = descriptor_batches(model, arm, chunks)
            report[name].append(margin(z, p, n).cpu().numpy())
    rows = {k: np.concatenate(v) for k, v in report.items()}
    base = rows['boq'] > 0.
    return {k: dict(queries=len(v), correct=int((v>0).sum()), changed_up=int(((v>0)&~base).sum()),
                    changed_down=int(((v<=0)&base).sum()), mean_margin=float(v.mean())) for k, v in rows.items()}


def train(model, arms, optimizers, cache, schedule, dev):
    path = OUT/'training.pt'
    start, trace, checks = 0, [], {}
    if path.exists():
        record = torch.load(path, weights_only=True, map_location='cpu')
        start, trace, checks = record['step'], record['trace'], record['development']
        for key in arms:
            arms[key].load_state_dict(record['arms'][key])
            optimizers[key].load_state_dict(record['optimizers'][key])
    if not checks:
        checks['0'] = development(model, arms, cache, dev)
        print('GSV dev 0', checks['0'], flush=True)
    loss_fn = first.VPRLossFunction().cuda()
    for step, places in enumerate(schedule[start:], start+1):
        batch = take(*cache, places)
        trace.append({name: update(model, name, arm, optimizers[name], *batch, loss_fn, step == 1)
                      for name, arm in arms.items()})
        if step % 64 == 0:
            checks[str(step)] = development(model, arms, cache, dev)
            print('GSV dev', step, checks[str(step)], flush=True)
        if step == 1 or step % 8 == 0:
            print('joint training', step, '/', STEPS, trace[-1], flush=True)
            temporary = path.with_suffix('.tmp')
            torch.save(dict(step=step, trace=trace, development=checks,
                            arms={k: v.state_dict() for k, v in arms.items()},
                            optimizers={k: v.state_dict() for k, v in optimizers.items()}), temporary)
            temporary.replace(path)
    write(OUT/'train.json', dict(trace=trace, development=checks))


@torch.inference_mode()
def evaluate(model, arms, choice):
    p = first.protocol
    data, tag, archived, q, g, truth, old, *_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    summary = OUT/f'{tag}.json'
    if summary.is_file():
        return
    cached = {name: np.empty_like(archived) for name in arms}
    capture = p.public.region.selected_features
    for step, (images, ids) in enumerate(DataLoader(data, batch_size=2, num_workers=4), 1):
        layers = capture(model, images.cuda())
        for name, arm in arms.items():
            v, _ = first.readout(model, arm, layers)
            cached[name][ids.numpy()] = v.cpu().numpy()
        if step == 1 or step % 1000 == 0:
            print(tag, 'encoded', int(ids[-1])+1, '/', len(data), flush=True)
    with np.load(PREVIOUS/f'{tag}_hits.npz') as prior:
        hits = {key: prior[key] for key in ('boq', 'abc')}
    hits['archived_ab'] = old
    hits.update({name: p.evaluation.compact_evaluate(v[g], v[q], truth)[1] for name, v in cached.items()})
    compare = dict(higher_gain_vs_hard_reference=p.scores(hits['higher_gain'], hits['hard_reference']),
                   protected_rank_vs_higher_gain=p.scores(hits['protected_rank'], hits['higher_gain']))
    np.savez_compressed(OUT/f'{tag}_hits.npz', **hits)
    report = dict(dataset=tag, queries=len(q), versus_boq={k: p.scores(v, hits['boq']) for k, v in hits.items()},
                  matched=compare)
    write(summary, report)
    print(tag, {k: v['correct'] for k, v in report['versus_boq'].items()}, flush=True)


def main():
    os.chdir(ROOT)
    p = first.protocol
    s = p.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 2200*1024**2:
        raise RuntimeError('Need 2200 MiB free on the experiment GPU')
    torch.cuda.set_per_process_memory_fraction(.07)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    args = s.rules.settings(True)
    data, index, source = s.rules.context(args)
    train_order = list(dict.fromkeys(k for row in source['config']['schedule'][128:] for k in row[:8]))
    places = train_order[:FIT_PLACES+DEV_PLACES]
    if len(places) != FIT_PLACES+DEV_PLACES:
        raise ValueError('Insufficient reserved GSV places')
    calibration = p.OUT/'calibration.json'
    tau = read(calibration)['ratio']
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        open_contract(OUT, dict(code=code_hash(Path(__file__)), prior=code_hash(Path(first.__file__)),
                                architecture=code_hash(ROOT/'src/models/chapter3_joint.py'),
                                calibration=sha(calibration), official=source['config']['checkpoint_sha256'],
                                fit_places=places[:FIT_PLACES], dev_places=places[FIT_PLACES:],
                                steps=STEPS, arms={k: [v[0], list(v[1]), v[2]] for k,v in ARMS.items()}), resume=True)
        model = s.intervention.complement.make_adapter(s.rules.author(args), .025)
        model.eval().requires_grad_(False)
        model.fusion_layers = (8, 10, 12)
        before = tensor_hash(model.visual)
        arms, opt = make_arms(model, tau)
        cache = cache_features(model, data, index['train_indices'], places)
        plan = match_batches(cache[1], cache[2], 0, FIT_PLACES, STEPS, SEED)
        dev = match_batches(cache[1], cache[2], FIT_PLACES, DEV_PLACES, 16, SEED+1)
        write(OUT/'schedule.json', dict(fit=plan, development=dev))
        train(model, arms, opt, cache, plan, dev)
        assert tensor_hash(model.visual) == before
        del cache, opt
        for arm in arms.values():
            arm.eval()
        torch.cuda.empty_cache()
        for choice in p.DATASETS:
            evaluate(model, arms, choice)


if __name__ == '__main__':
    main()
