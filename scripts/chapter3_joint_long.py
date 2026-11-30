"""Train a fixed-budget A+B and two hard-example readers from fresh initialization."""

from copy import deepcopy
import fcntl
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_budget as v7

v6, prior, v3, first, p = v7.v6, v7.prior, v7.v3, v7.first, v7.p
OUT = Path('logs/chapter3_joint_v8_long_seed42')
STEPS = 1024
BUDGET_MULTIPLIER = 1.25
LEARNING_RATES = (4e-4, 8e-4)
C_WEIGHTS = (.07, .10, .035, .50)
ARMS = {
    'ab': ('ab', False, False),
    'abc_shared': ('abc', False, True),
    'abc_gated': ('abc', False, True),
}


class GatedRouter(v6.BoundedRouter):
    """Modulate the regional correction using the current image's feature statistics."""

    def __init__(self, channels, blocks):
        super().__init__(channels, blocks, grouped=False)
        self.gate = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 32), nn.GELU(),
                                  nn.Linear(32, len(blocks)))
        nn.init.normal_(self.gate[-1].weight, std=.005)
        nn.init.zeros_(self.gate[-1].bias)

    def bias(self, regions, query, block, size):
        stats = torch.cat((regions.mean(1), regions.std(1, unbiased=False)), dim=1)
        strength = .15 + 1.70 * self.gate(stats)[:, block].sigmoid()
        shared = super().bias(regions, query, block, size)
        return strength[:, None, None] * shared


def build(model, tau):
    torch.manual_seed(v3.SEED)
    residual = v6.DepthGatedResidual(model.neck).cpu()
    agg = model.visual.aggregator
    channels, blocks = agg.proj_c.in_channels, agg.boqs
    shared = v6.BoundedRouter(channels, blocks, grouped=False)
    gated = GatedRouter(channels, blocks)
    mismatch = gated.load_state_dict(shared.state_dict(), strict=False)
    assert not mismatch.unexpected_keys and all(k.startswith('gate.') for k in mismatch.missing_keys)
    with torch.no_grad():
        for router in (shared, gated):
            router.scale.fill_(.02)
    del model.neck

    trials = {}
    for name, router in zip(ARMS, (None, shared, gated)):
        budget = v7.ResidualBudget(tau * BUDGET_MULTIPLIER, 'fixed')
        arm = v6.JointAdapter(deepcopy(residual), budget, router, cross_layer=True).cuda()
        parts = [arm.a] if router is None else [arm.a, arm.c]
        groups = [{'params': list(part.parameters()), 'lr': rate}
                  for part, rate in zip(parts, LEARNING_RATES)]
        trials[name] = (arm, torch.optim.AdamW(groups, weight_decay=.001), False)
    return trials


def hard_objective(z, reference, labels, coords, targets):
    """Train against all eligible rivals in the batch and protect existing near ties."""
    good, bad = prior.hard.masks(labels, coords)
    assert bool(good.any(dim=1).all()) and bool(bad.any(dim=1).all())
    reference_scores = reference @ reference.T
    scores = z @ z.T
    reference_pos = reference_scores.masked_fill(~good, -2.).amax(1)
    reference_neg = reference_scores.masked_fill(~bad, -2.).amax(1)
    reference_margin = reference_pos - reference_neg
    current_neg = scores.masked_fill(~bad, -2.).amax(1)
    margin = scores.masked_fill(~good, -2.).amax(1) - current_neg

    hard = reference_margin < .08
    errors = reference_margin <= 0.
    repair_weight = torch.exp(-reference_margin.abs() / .06) * hard
    if targets:
        forced = torch.tensor([row[0] for row in targets], device=z.device)
        # Keep the original difficult cross-view queries represented in broader batches.
        repair_weight[forced] = repair_weight[forced].clamp_min(.5)
    repair = (F.softplus((.012 - margin) / .025) * repair_weight).sum()
    repair = repair / repair_weight.sum().clamp_min(1.)

    correct = (reference_margin > 0.) & (reference_margin < .12)
    protect = F.relu(reference_margin.clamp(max=.045) - margin) * correct
    protect = protect.sum() / (.025 * correct.sum().clamp_min(1))
    inflate = F.relu(current_neg - reference_neg - .001) * correct
    inflate = inflate.sum() / (.025 * correct.sum().clamp_min(1))
    stay = (z - reference).square().sum(1).mean()
    loss = sum(weight * value for weight, value in zip(C_WEIGHTS, (repair, protect, inflate, stay)))
    return loss, dict(anchors=len(z), near=int(hard.sum()), wrong=int(errors.sum()),
                      protected=int(correct.sum()))


def update(model, trial, batch, loss_fn, key, step, targets):
    rate_multiplier = .25 + .75 * (1. + math.cos(math.pi * (step - 1) / (STEPS - 1))) / 2.
    for group, rate in zip(trial[1].param_groups, LEARNING_RATES):
        group['lr'] = rate * rate_multiplier
    return v7.update(model, trial, batch, loss_fn, key, step, targets)


def schedule(bank, source):
    plan = OUT / 'schedule.json'
    if plan.exists():
        return v6.read(plan)['batches']
    original = v6.read(source)['batches']
    assert len(original) == STEPS // 2
    hard_batches = prior.hard.match_batches(bank[1], bank[2], 0, v3.POOL, STEPS, v3.SEED + 812)
    forced = [row for row in original if row['targets']]
    assert forced
    batches = [forced[(i // 4) % len(forced)] if i % 4 == 1 else dict(places=places, targets=[])
               for i, places in enumerate(hard_batches)]
    v6.write(plan, dict(batches=batches, forced_steps=sum(bool(r['targets']) for r in batches)))
    return batches


@torch.inference_mode()
def evaluate(model, arms, choice):
    ds, tag, template, q, g, truth, *_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    path = OUT / f'{tag}.json'
    if path.exists():
        return
    values = {k: np.empty_like(template) for k in arms}
    capture = p.public.region.selected_features
    for step, (images, ids) in enumerate(DataLoader(ds, batch_size=2, num_workers=4), 1):
        layers = capture(model, images.cuda())
        for name, arm in arms.items():
            values[name][ids.numpy()] = first.readout(model, arm, layers)[0].cpu().numpy()
        if step == 1 or step % 1000 == 0:
            print(tag, 'encoded', int(ids[-1]) + 1, '/', len(ds), flush=True)
    with np.load(v7.OUT / f'{tag}_hits.npz') as old:
        hits = {name: old[name] for name in ('boq', 'v5_joint', 'v6_joint')}
        hits['v7_joint'] = old['abc']
    hits.update({name: p.evaluation.compact_evaluate(v[g], v[q], truth)[1]
                 for name, v in values.items()})
    pairs = (('ab', 'abc_shared'), ('ab', 'abc_gated'), ('abc_shared', 'abc_gated'))
    report = dict(dataset=tag, queries=len(q),
                  versus_boq={k: p.scores(v, hits['boq']) for k, v in hits.items()},
                  paired={b+'_vs_'+a: p.scores(hits[b], hits[a]) for a, b in pairs})
    np.savez_compressed(OUT / f'{tag}_hits.npz', **hits)
    v6.write(path, report)
    print(tag, {name: result['correct'] for name, result in report['versus_boq'].items()}, flush=True)


def main():
    os.chdir(ROOT)
    s = p.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 1900*1024**2:
        raise RuntimeError('Need 1900 MiB free after CUDA initialization')
    torch.cuda.set_per_process_memory_fraction(.065)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    recipe = v3.OUT / 'recipe.json'
    source_plan = prior.OUT / 'schedule.json'
    src = v3.OUT / 'bank'
    bank = (tuple(np.load(src/f'l{k}.npy', mmap_mode='r') for k in (8, 10, 12)),
            np.load(src/'boq.npy'), np.load(src/'gps.npy'))
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        v6.open_contract(OUT, dict(code=v6.code_hash(Path(__file__)),
                                  dependencies={path.name: v6.code_hash(path) for path in
                                                map(lambda module: Path(module.__file__), (v7, v6, prior))},
                                  recipe=v6.sha(recipe), source=v6.sha(source_plan),
                                  seed=v3.SEED, steps=STEPS, learning_rates=list(LEARNING_RATES),
                                  budget_multiplier=BUDGET_MULTIPLIER,
                                  c_weights=list(C_WEIGHTS), arms={k:list(v) for k,v in ARMS.items()}), resume=True)
        batches = schedule(bank, source_plan)
        assert len(batches) == STEPS
        print('schedule', len(batches), 'steps', sum(bool(row['targets']) for row in batches),
              'forced batches', len({p for row in batches for p in row['places']}), 'training places', flush=True)
        config = s.rules.settings(True)
        model = s.intervention.complement.make_adapter(s.rules.author(config), .025)
        model.eval().requires_grad_(False)
        model.fusion_layers = (8, 10, 12)
        frozen = v6.tensor_hash(model.visual)
        trials = build(model, v6.read(recipe)['tau'])
        print('trainable parameter counts', {k:sum(x.numel() for x in arm.parameters())
                                              for k,(arm,_,_) in trials.items()}, flush=True)
        prior.OUT, prior.ARMS, prior.update, prior.c_auxiliary = OUT, ARMS, update, hard_objective
        prior.train(model, trials, bank, batches)
        assert v6.tensor_hash(model.visual) == frozen
        arms = {k:trial[0].eval() for k,trial in trials.items()}
        del trials, bank
        torch.cuda.empty_cache()
        for choice in p.DATASETS:
            evaluate(model, arms, choice)


if __name__ == '__main__':
    main()
