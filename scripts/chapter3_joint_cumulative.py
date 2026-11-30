"""Screen joint settings on GSV and train the cumulative A, A+B, A+B+C ablation."""

import fcntl
import os
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_hard_rank as hard
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches, tensor_hash
from scripts.train_slgd import code_hash, read, sha, write
from src.models.chapter3_joint import JointAdapter, RawResidual, ResidualControl

first = hard.first
p = first.protocol
OUT = Path('logs/chapter3_joint_v3_cumulative_seed42')
SEED, POOL, MONITOR = 42, 1024, 384
SCREEN_STEPS, TOTAL_STEPS = 192, 512
ARMS = {'reference': (10., (3e-4, 8e-4, 5e-4), False),
        'balanced': (8., (4e-4, 1.2e-3, 8e-4), False),
        'balanced_light_guard': (8., (4e-4, 1.2e-3, 8e-4), True)}


class Budget(ResidualControl):
    def __init__(self, tau, gain, adaptive):
        super().__init__(tau, first.PATCH_CAP, adaptive)
        self.gain = gain

    def forward(self, last, raw):
        return super().forward(last, self.gain*raw)


def initial_arm(model, tau):
    torch.manual_seed(SEED)
    a = RawResidual(model.neck)
    agg = model.visual.aggregator
    router = p.public.c.SharedRouter(agg.proj_c.in_channels, agg.boqs)
    with torch.no_grad():
        router.scale.fill_(.02)
    b = Budget(tau, 1., True)
    del model.neck
    return JointAdapter(a, b, router, cross_layer=True).cpu()


def build(initial, settings, kind):
    gain, rates, guard = ARMS[settings]
    arm = deepcopy(initial)
    arm.b.gain = gain
    if kind == 'a':
        arm.b.scorer = None
    if kind in ('a', 'ab'):
        arm.c = None
    arm.cuda().requires_grad_(True)
    trainables = [list(part.parameters()) if part is not None else [] for part in (arm.a, arm.b, arm.c)]
    optimizer = torch.optim.AdamW([{'params': v, 'lr': rate} for v, rate in zip(trainables, rates) if v],
                                  weight_decay=.001)
    return arm, optimizer, guard


@torch.no_grad()
def feature_bank(model, data, index, places):
    cache = OUT/'bank'
    cache.mkdir(exist_ok=True)
    names = [cache/f'l{k}.npy' for k in (8, 10, 12)]
    if (cache/'complete.json').exists():
        return tuple(np.load(n, mmap_mode='r') for n in names), np.load(cache/'boq.npy'), np.load(cache/'gps.npy')
    rows = 4*len(places)
    maps = [np.lib.format.open_memmap(n, mode='w+', dtype=np.float16, shape=(rows, 768, 20, 20)) for n in names]
    desc = np.empty((rows, 12288), dtype=np.float32)
    gps = np.empty((rows, 2), dtype=np.float64)
    schedule = [places[i:i+8] for i in range(0, len(places), 8)]
    loader = DataLoader(PlaceBatches(data, index, schedule), batch_size=None, num_workers=4)
    cursor = 0
    for i, (images, ids, xy) in enumerate(loader):
        assert ids[::4].tolist() == schedule[i]
        gps[cursor:cursor+len(images)] = xy.numpy()
        for pixels in images.split(2):
            layers = p.public.region.selected_features(model, pixels.cuda())
            batch_rows = slice(cursor, cursor+len(pixels))
            for dst, value in zip(maps, layers):
                dst[batch_rows] = value.half().cpu().numpy()
            desc[batch_rows] = model.readout(layers[-1]).cpu().numpy()
            cursor += len(pixels)
        if (i+1)%16 == 0:
            print('GSV cached', cursor, '/', rows, flush=True)
    assert cursor == rows
    for dst in maps:
        dst.flush()
    np.save(cache/'boq.npy', desc)
    np.save(cache/'gps.npy', gps)
    write(cache/'complete.json', {'images': rows, 'places': len(places)})
    return maps, desc, gps


def rival_table(desc, coords, offset, places):
    rows = hard.rows_from_places(range(offset, offset+places))
    gps = coords[rows]
    z = torch.from_numpy(desc[rows]).cuda()
    score = (z@z.T).cpu().numpy()
    same = np.arange(places*4)//4
    positive_mask = same[:, None] == same[None, :]
    np.fill_diagonal(positive_mask, False)
    positive = np.min(np.where(positive_mask, score, np.inf), axis=1)
    safe = first.distance_metres(gps, gps).reshape(places, 4, places, 4).min(axis=(1, 3)) >= 50.
    np.fill_diagonal(safe, False)
    popularity = (score-positive[:, None]).reshape(places, 4, places, 4).max(axis=(1, 3))
    valid = np.where(safe, popularity, -np.inf)
    assert (safe.sum(1) >= 10).all()
    return np.argsort(-valid, axis=1, kind='stable')[:, :10], valid.max(1)


def fit_schedule(candidates, difficulty):
    rng = np.random.default_rng(SEED)
    top_half = np.argsort(-difficulty, kind='stable')[:len(difficulty)//2]
    schedule = []
    for step in range(TOTAL_STEPS):
        if step % 4 == 3:
            schedule.append(rng.choice(len(difficulty), 8, replace=False).tolist())
            continue
        selected = []
        pool = top_half if step % 3 else np.arange(len(difficulty))
        for anchor in rng.permutation(pool):
            if anchor in selected:
                continue
            options = [int(i) for i in candidates[anchor, :6] if i not in selected]
            if options:
                selected.extend((int(anchor), int(rng.choice(options))))
            if len(selected) == 8:
                break
        assert len(selected) == 8
        schedule.append(selected)
    return schedule


def monitor_schedule(candidates, difficulty):
    # Deterministic hardest held anchors. Alternate a distinct rival where available.
    anchors = np.argsort(-difficulty, kind='stable')[:64]
    pairs = [(int(anchor)+POOL, int(candidates[anchor, 0])+POOL) for anchor in anchors]
    return [pairs[i:i+4] for i in range(0, len(pairs), 4)]


def pack(bank, places):
    layers, desc, coords = bank
    rows = hard.rows_from_places(places)
    tensors = [torch.from_numpy(np.asarray(v[rows])).split(2) for v in layers]
    return tuple(zip(*tensors)), torch.from_numpy(desc[rows]).cuda(), coords[rows], torch.as_tensor(
        np.repeat(places, 4), device='cuda')


def cuda_layers(features):
    return tuple(v.cuda().float() for v in features)


def descriptors(model, arm, packed):
    return torch.cat([first.readout(model, arm, cuda_layers(f))[0] for f in packed])


def light_guard(z, ref, labels, coords):
    positive, negative = hard.masks(labels, coords)
    old = hard.margin(ref, positive, negative)
    now = hard.margin(z, positive, negative)
    nearby = (old > 0.) & (old < .12)
    keep = (F.relu(old.clamp(max=.035)-now)*nearby).sum() / (.04 * nearby.sum().clamp_min(1))
    hard_rows = old < .08
    repair = (F.softplus((.015-now)/.04)*hard_rows).sum() / hard_rows.sum().clamp_min(1)
    return .10*keep + .10*repair


def update(model, trial, batch, loss_fn, verify):
    arm, optimizer, use_guard = trial
    packed, ref, gps, labels = batch
    with torch.no_grad():
        batch_z = descriptors(model, arm, packed)
    batch_z.requires_grad_(True)
    loss = first.objective(batch_z, ref, labels, gps, loss_fn)
    if use_guard:
        loss = loss + light_guard(batch_z, ref, labels, gps)
    assert bool(loss.isfinite())
    dz, = torch.autograd.grad(loss, batch_z)
    optimizer.zero_grad(set_to_none=True)
    bounds = torch.zeros(2, device='cuda')
    for i, (features, gradient) in enumerate(zip(packed, dz.split(2))):
        layers = cuda_layers(features)
        z, delta = first.readout(model, arm, layers)
        if verify and i == 0:
            torch.testing.assert_close(z, batch_z[:len(z)], rtol=2e-4, atol=2e-6)
        with torch.no_grad():
            f = layers[-1]
            patch = (delta.norm(dim=1)/f.norm(dim=1).clamp_min(1e-12)).max()
            image = (p.norm(delta)/p.norm(f).clamp_min(1e-12)).max()
            bounds = torch.maximum(bounds, torch.stack((patch, image)))
        z.backward(gradient)
    peak_patch, peak_image = bounds.tolist()
    assert peak_patch <= first.PATCH_CAP+1e-6 and peak_image <= arm.b.budget+1e-6
    gradients = [float(torch.nn.utils.clip_grad_norm_(group['params'], 1., error_if_nonfinite=True))
                 for group in optimizer.param_groups]
    if verify:
        assert min(gradients) > 1e-10, gradients
    optimizer.step()
    return dict(loss=float(loss.detach()), gradients=gradients, patch=peak_patch, image=peak_image)


@torch.no_grad()
def probe(model, trials, bank, schedule):
    all_margins = {k: [] for k in ('boq', *trials)}
    best_margins = {k: [] for k in all_margins}
    for pairs in schedule:
        # Evaluate the four intended pairs separately, including when their places repeat.
        for anchor, rival in pairs:
            packed, ref, _, _ = pack(bank, (anchor, rival))
            vectors = {'boq': ref, **{name: descriptors(model, trial[0], packed) for name, trial in trials.items()}}
            for name, z in vectors.items():
                sim = z[:4] @ z.T
                eye = torch.eye(4, device=z.device, dtype=torch.bool)
                wrong = sim[:, 4:].amax(1)
                all_margins[name].append((sim[:, :4].masked_fill(eye, 2.).amin(1)-wrong).cpu().numpy())
                best_margins[name].append((sim[:, :4].masked_fill(eye, -2.).amax(1)-wrong).cpu().numpy())
    base = np.concatenate(all_margins['boq'])
    hard_rows = base < .12
    if not hard_rows.any():
        raise ValueError('GSV monitor contains no near-margin rows')
    results = {}
    for name, values in all_margins.items():
        m = np.concatenate(values)
        best = np.concatenate(best_margins[name])
        results[name] = dict(queries=len(m), hard_queries=int(hard_rows.sum()), worst_view_correct=int((m>0).sum()),
                             best_view_correct=int((best>0).sum()), hard_mean_margin=float(m[hard_rows].mean()))
    return results


def save_atomic(path, table):
    tmp = path.with_suffix('.tmp')
    torch.save(table, tmp)
    tmp.replace(path)


def fit(model, trials, bank, schedule, ends, path):
    steps = dict.fromkeys(trials, 0)
    traces = {name: [] for name in trials}
    if path.exists():
        stored = torch.load(path, weights_only=True, map_location='cpu')
        for name, (arm, opt, _) in trials.items():
            arm.load_state_dict(stored[name]['weights'])
            opt.load_state_dict(stored[name]['optimizer'])
            steps[name], traces[name] = stored[name]['step'], stored[name]['trace']
    loss_fn = first.VPRLossFunction().cuda()
    for i in range(min(steps.values())+1, ends+1):
        batch = pack(bank, schedule[i-1])
        for name, trial in trials.items():
            if i > steps[name]:
                traces[name].append(update(model, trial, batch, loss_fn, i == 1))
                steps[name] = i
        if i == 1 or i % 16 == 0 or i == ends:
            details = {name: [round(trace[-1]['image']*100, 4), trace[-1]['gradients']]
                       for name, trace in traces.items() if trace}
            print(path.stem, 'steps', i, '/', ends, details, flush=True)
            save_atomic(path, {name: dict(step=steps[name], trace=traces[name], weights=arm.state_dict(),
                                           optimizer=opt.state_dict()) for name, (arm,opt,_) in trials.items()})
    return traces


@torch.inference_mode()
def evaluate(model, trials, choice):
    data, tag, archived, q, g, truth, old, *_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    summary = OUT/f'{tag}.json'
    if summary.exists():
        return
    cache = {name: np.empty_like(archived) for name in trials}
    for i, (images, ids) in enumerate(DataLoader(data, batch_size=2, num_workers=4), 1):
        layers = p.public.region.selected_features(model, images.cuda())
        for name, (arm, _, _) in trials.items():
            cache[name][ids.numpy()] = first.readout(model, arm, layers)[0].cpu().numpy()
        if i == 1 or i % 1000 == 0:
            print(tag, 'encoded', int(ids[-1])+1, '/', len(data), flush=True)
    with np.load(hard.PREVIOUS/f'{tag}_hits.npz') as src:
        hits = {'boq': src['boq'], 'short_joint': src['abc']}
    with np.load(hard.OUT/f'{tag}_hits.npz') as src:
        hits['previous_tuned_abc'] = src['higher_gain']
    hits['staged_ab'] = old
    hits.update({name: p.evaluation.compact_evaluate(v[g], v[q], truth)[1] for name, v in cache.items()})
    np.savez_compressed(OUT/f'{tag}_hits.npz', **hits)
    metrics = dict(dataset=tag, queries=len(q), versus_boq={k: p.scores(v,hits['boq']) for k,v in hits.items()},
                   cumulative={b: dict(control=a, **p.scores(hits[b], hits[a]))
                               for a,b in [('boq','a'), ('a','ab'), ('ab','abc')]})
    print(tag, {name: row['correct'] for name, row in metrics['versus_boq'].items()}, flush=True)
    write(summary, metrics)


def main():
    os.chdir(ROOT)
    s = p.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 2200*1024**2:
        raise RuntimeError('Need 2200 MiB free on the expected GPU')
    torch.cuda.set_per_process_memory_fraction(.07)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    config = s.rules.settings(True)
    data, index, source = s.rules.context(config)
    original = list(dict.fromkeys(k for row in source['config']['schedule'] for k in row[:8]))
    rng = np.random.default_rng(SEED+32)
    places = rng.choice(original, POOL+MONITOR, replace=False).tolist()
    assert not set(places[:POOL]) & set(places[POOL:])
    tau = read(p.OUT/'calibration.json')['ratio']
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        open_contract(OUT, dict(code=code_hash(Path(__file__)), source=code_hash(Path(hard.__file__)),
                                architecture=code_hash(ROOT/'src/models/chapter3_joint.py'),
                                train_places=places[:POOL], monitor_places=places[POOL:],
                                screen=SCREEN_STEPS, steps=TOTAL_STEPS, seed=SEED, tau=tau,
                                arms={k:[v[0],list(v[1]),v[2]] for k,v in ARMS.items()},
                                published_checkpoint=source['config']['checkpoint_sha256']), resume=True)
        model = s.intervention.complement.make_adapter(s.rules.author(config), .025)
        model.eval().requires_grad_(False)
        model.fusion_layers = (8,10,12)
        digest = tensor_hash(model.visual)
        initial = initial_arm(model, tau)
        bank = feature_bank(model, data, index['train_indices'], places)
        fit_rows = fit_schedule(*rival_table(bank[1], bank[2], 0, POOL))
        dev_rows = monitor_schedule(*rival_table(bank[1], bank[2], POOL, MONITOR))
        write(OUT/'schedule.json', dict(fit=fit_rows, monitor=dev_rows))
        screen = {name: build(initial, name, 'abc') for name in ARMS}
        screen_path = OUT/'screen.pt'
        fit(model, screen, bank, fit_rows, SCREEN_STEPS, screen_path)
        observed = probe(model, screen, bank, dev_rows)
        selected = max(ARMS, key=lambda k: (observed[k]['worst_view_correct'], observed[k]['hard_mean_margin']))
        write(OUT/'selection.json', dict(selected=selected, rule=['worst_view_correct', 'hard_mean_margin'], observed=observed))
        print('GSV screening winner', selected, observed, flush=True)
        del screen
        torch.cuda.empty_cache()
        trials = {name: build(initial, selected, name) for name in ('a', 'ab', 'abc')}
        final_path = OUT/'training.pt'
        if not final_path.exists():
            prefix = torch.load(screen_path, weights_only=True, map_location='cpu')[selected]
            partial = {key: dict(step=0, trace=[], weights=arm.state_dict(), optimizer=opt.state_dict())
                       for key, (arm,opt,_) in trials.items() if key != 'abc'}
            save_atomic(final_path, {**partial, 'abc':prefix})
        trace = fit(model, trials, bank, fit_rows, TOTAL_STEPS, final_path)
        write(OUT/'train.json', dict(steps=TOTAL_STEPS, selection=selected, trace=trace))
        assert tensor_hash(model.visual) == digest
        del bank, initial
        for arm, optimizer, _ in trials.values():
            arm.eval()
            optimizer.state.clear()
        torch.cuda.empty_cache()
        for choice in p.DATASETS:
            evaluate(model, trials, choice)


if __name__ == '__main__':
    main()
