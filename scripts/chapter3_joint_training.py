"""Train the Chapter 3 modules jointly with matched, independently trained controls."""

import argparse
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
from scripts import chapter3_b_independent_clamp as protocol
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches, tensor_hash
from scripts.train_slgd import code_hash, read, sha, write
from src.losses.vpr_losses import VPRLossFunction
from src.models.chapter3_joint import JointAdapter, RawResidual, ResidualControl
from src.slgd_hard_protocol import distance_metres
from src.slgd_mid_supervision import MID_POLICY, gps_filtered_retrieval

ARMS = {
    'a': (True, False, False),
    'ab': (True, True, False),
    'ac': (True, False, True),
    'abc': (True, True, True),
    'abc_l12': (False, True, True),
}
PATCH_CAP = .035
PLACES = 8
MICROBATCH = 1
LEARNING_RATES = {'a': 1e-4, 'b': 2.5e-4, 'c': 2.5e-4}


def readout(model, adapter, layers):
    enhanced, delta = adapter.features(layers)
    if adapter.c is None:
        return model.readout(enhanced), delta
    return protocol.public.c.read(model.visual.aggregator, enhanced, adapter.c), delta


def make_arms(model, tau, seed):
    torch.manual_seed(seed)
    a = RawResidual(model.neck)
    b = ResidualControl(tau, PATCH_CAP, adaptive=True)
    agg = model.visual.aggregator
    c = protocol.public.c.SharedRouter(agg.proj_c.in_channels, agg.boqs)
    with torch.no_grad():
        c.scale.fill_(.02)
    del model.neck
    arms, optimizers = {}, {}
    for name, (cross, adaptive, routed) in ARMS.items():
        controller = deepcopy(b) if adaptive else ResidualControl(tau, PATCH_CAP, adaptive=False)
        arm = JointAdapter(deepcopy(a), controller, deepcopy(c) if routed else None, cross).cuda()
        arm.requires_grad_(True)
        arms[name] = arm
        groups = [{'params': list(part.parameters()), 'lr': LEARNING_RATES[key], 'name': key}
                  for key, part in arm.named_children() if any(True for _ in part.parameters())]
        optimizers[name] = torch.optim.AdamW(groups, weight_decay=.001)
    return arms, optimizers


def objective(z, reference, labels, coords, loss_fn):
    base = gps_filtered_retrieval(loss_fn, z, labels, coords)
    sim = z @ z.T
    positive = labels[:, None] == labels[None, :]
    positive.fill_diagonal_(False)
    distance = torch.as_tensor(distance_metres(coords, coords), device=z.device)
    negative = (labels[:, None] != labels[None, :]) & (distance >= MID_POLICY['negative_exclusion_metres'])
    has_negative = negative.any(dim=1)
    strongest = sim.masked_fill(~negative, -2.).amax(1)
    worst_view = sim.masked_fill(~positive, 2.).amin(1)
    rank = (F.softplus((strongest - worst_view) / .04) * has_negative).sum() / has_negative.sum().clamp_min(1)
    anchor = (z - reference).square().sum(1).mean()
    return base + .20 * rank + anchor


def update(model, arm, optimizer, saved, reference, labels, coords, loss_fn, verify):
    # Exact batch loss, one activation microbatch resident at any time. No dropout is active.
    with torch.no_grad():
        descriptors = torch.cat([readout(model, arm, tuple(x.cuda() for x in features))[0]
                                 for features in saved])
    descriptors.requires_grad_(True)
    loss = objective(descriptors, reference, labels, coords, loss_fn)
    if not bool(loss.isfinite()):
        raise ValueError('Nonfinite joint objective')
    (gradient,) = torch.autograd.grad(loss, descriptors)
    optimizer.zero_grad(set_to_none=True)
    largest = torch.zeros(2, device='cuda')
    for i, (features, dz) in enumerate(zip(saved, gradient.split(MICROBATCH))):
        layers = tuple(x.cuda() for x in features)
        z, delta = readout(model, arm, layers)
        if verify and i == 0:
            torch.testing.assert_close(z, descriptors[:len(z)], rtol=2e-4, atol=2e-6)
        with torch.no_grad():
            last = layers[-1]
            patch = (delta.norm(dim=1) / last.norm(dim=1).clamp_min(1e-12)).max()
            whole = (protocol.norm(delta) / protocol.norm(last).clamp_min(1e-12)).max()
            largest = torch.maximum(largest, torch.stack((patch, whole)))
        z.backward(dz)
    maxima = largest.tolist()
    if maxima[0] > PATCH_CAP + 1e-6 or maxima[1] > arm.b.budget + 1e-6:
        raise ValueError(f'Joint residual exceeded B limits: {maxima}')
    norms = {}
    for group in optimizer.param_groups:
        params = group['params']
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        norms[group['name']] = float(norm)
        if verify and (float(norm) <= 1e-10 or any(p.grad is None for p in params)):
            raise ValueError(f'No first-step gradient for {group["name"]}')
    before = {k: next(part.parameters()).detach().clone() for k, part in arm.named_children()
              if k in norms} if verify else {}
    optimizer.step()
    if verify and any(torch.equal(tensor, next(getattr(arm, key).parameters())) for key, tensor in before.items()):
        raise ValueError('A trainable module did not update in the shared step')
    return dict(loss=float(loss), grad=norms, peak_patch=maxima[0], peak_image=maxima[1])


def train(model, arms, optimizers, data, index, schedule, out):
    path = out / 'training.pt'
    start, trace = 0, []
    if path.is_file():
        saved = torch.load(path, weights_only=True, map_location='cpu')
        start, trace = saved['steps'], saved['trace']
        for key, arm in arms.items():
            arm.load_state_dict(saved['arms'][key])
            optimizers[key].load_state_dict(saved['optimizers'][key])
    loss_fn = VPRLossFunction().cuda()
    loader = DataLoader(PlaceBatches(data, index, schedule[start:]), batch_size=None, num_workers=3)
    encode = protocol.public.region.selected_features
    for step, (images, ids, gps) in enumerate(loader, start+1):
        cached, ref = [], []
        with torch.no_grad():
            for pixels in images.split(2):
                layers = encode(model, pixels.cuda())
                ref.append(model.readout(layers[-1]))
                pieces = [x.cpu().split(MICROBATCH) for x in layers]
                cached.extend(zip(*pieces))
        ref = torch.cat(ref)
        labels, coords = ids.cuda(), gps.numpy()
        row = {key: update(model, arm, optimizers[key], cached, ref, labels, coords, loss_fn, step == 1)
               for key, arm in arms.items()}
        trace.append(row)
        if step == 1 or step % 8 == 0 or step == len(schedule):
            print('joint epoch steps', step, '/', len(schedule), row, flush=True)
            tmp = path.with_suffix('.tmp')
            torch.save(dict(steps=step, trace=trace, arms={k: v.state_dict() for k, v in arms.items()},
                            optimizers={k: v.state_dict() for k, v in optimizers.items()}), tmp)
            tmp.replace(path)
    write(out/'train.json', dict(steps=len(schedule), first=trace[0], last=trace[-1], trace=trace))


@torch.inference_mode()
def evaluate(model, arms, out, choice):
    dataset, tag, archived, q, g, truth, archived_hits, *_ = next(protocol.evaluation.benchmark(*protocol.DATASETS[choice]))
    path = out/f'{tag}.json'
    if path.exists():
        return
    banks = {name: np.empty_like(archived) for name in ('boq', *arms)}
    encode = protocol.public.region.selected_features
    for step, (images, ids) in enumerate(DataLoader(dataset, batch_size=2, num_workers=4), 1):
        layers = encode(model, images.cuda())
        rows = ids.numpy()
        banks['boq'][rows] = model.readout(layers[-1]).cpu().numpy()
        for name, arm in arms.items():
            z, _ = readout(model, arm, layers)
            banks[name][rows] = z.cpu().numpy()
        if step == 1 or step % 1000 == 0:
            print(tag, 'encoded', int(ids[-1])+1, '/', len(dataset), flush=True)
    hits = {key: protocol.evaluation.compact_evaluate(value[g], value[q], truth)[1] for key, value in banks.items()}
    hits['archived_ab'] = archived_hits
    np.savez_compressed(out/f'{tag}_hits.npz', **hits)
    pairs = [('a', 'boq'), ('ab', 'a'), ('ac', 'a'), ('abc', 'ab'), ('abc', 'ac'), ('abc', 'abc_l12')]
    report = dict(dataset=tag, queries=len(q), galleries=len(g), metrics=['R@1','R@10'],
                  versus_boq={key: protocol.scores(value, hits['boq']) for key, value in hits.items()},
                  ablations={f'{new}_vs_{old}': protocol.scores(hits[new], hits[old]) for new, old in pairs})
    print(tag, report['versus_boq'], flush=True)
    write(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dataset', nargs='+', choices=tuple(protocol.DATASETS), default=list(protocol.DATASETS))
    args = parser.parse_args()
    if not 1 <= args.steps <= 2048:
        parser.error('Require 1–2048 steps')
    os.chdir(ROOT)
    s = protocol.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 2200 * 1024**2:
        raise RuntimeError('Need 2200 MiB free on the verified experiment GPU')
    torch.cuda.set_per_process_memory_fraction(.07)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    s_args = s.rules.settings(True)
    data, cache, source = s.rules.context(s_args)
    schedule = [row[:PLACES] for row in source['config']['schedule'][:args.steps]]
    calibration = protocol.OUT / 'calibration.json'
    tau = read(calibration)['ratio']
    out = Path(f'logs/chapter3_joint_v1_steps{args.steps}_seed{args.seed}')
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        open_contract(out, dict(arms={k: list(v) for k, v in ARMS.items()},
                            code=code_hash(Path(__file__)), architecture=code_hash(ROOT/'src/models/chapter3_joint.py'),
                            budget=tau, patch_cap=PATCH_CAP, calibration_sha=sha(calibration),
                            schedule=schedule, seed=args.seed, learning_rates=LEARNING_RATES), resume=True)
        model = s.intervention.complement.make_adapter(s.rules.author(s_args), .025)
        model.eval().requires_grad_(False)
        model.fusion_layers = (8, 10, 12)
        frozen = tensor_hash(model.visual)
        arms, opt = make_arms(model, tau, args.seed)
        parameters = {key: sum(p.numel() for p in arm.parameters()) for key, arm in arms.items()}
        print('trainable parameters:', parameters, flush=True)
        train(model, arms, opt, data, cache['train_indices'], schedule, out)
        assert tensor_hash(model.visual) == frozen
        for arm in arms.values():
            arm.eval()
        del opt
        torch.cuda.empty_cache()
        for choice in args.dataset:
            evaluate(model, arms, out, choice)


if __name__ == '__main__':
    main()
