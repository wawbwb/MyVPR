"""Isolate joint residual limiting and test an image-conditioned B."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_structure as v6

prior, v3, first, p = v6.prior, v6.v3, v6.first, v6.p
OUT = Path('logs/chapter3_joint_v7_budget_seed42')
ARMS = {
    'a': ('a', False, False),
    'ab_fixed': ('ab', False, False),
    'ab_adaptive': ('ab', False, False),
    'abc': ('abc', False, True),
}
B_WEIGHT = 0.
C_WEIGHTS = v6.C_WEIGHTS
GAIN = 8.
A_LR, B_LR, C_LR = 4e-4, 8e-4, 8e-4
MIN_BUDGET_FRACTION = .70
DIAGNOSTICS = ('raw_image_mean', 'kept_image_mean', 'patch_over_share',
               'image_over_share', 'image_ceiling_mean')


class ResidualBudget(nn.Module):
    """Keep A linear and apply a fixed or image-adaptive budget entirely in B."""

    def __init__(self, tau, mode):
        super().__init__()
        self.mode, self.gain = mode, GAIN
        self.budget = tau if mode != 'linear' else float('inf')
        self.patch_cap = first.PATCH_CAP if mode != 'linear' else float('inf')
        self.telemetry = []
        self.track = False
        self.image_gate = None
        if mode == 'adaptive':
            # Condition the maximum residual on image context and raw residual energy.
            self.image_gate = nn.Sequential(nn.Linear(769, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.normal_(self.image_gate[-1].weight, std=.005)
            nn.init.zeros_(self.image_gate[-1].bias)

    def forward(self, last, raw):
        feature = last.norm(dim=1, keepdim=True)
        coeff = .025 * self.gain * (last.shape[1] ** -.5)
        proposal = coeff * feature * raw
        reference = p.norm(last).clamp_min(1e-12)
        cap = self.budget * reference
        patch_over = torch.zeros((), device=last.device)
        image_over = torch.zeros((), device=last.device)
        if self.mode == 'linear':
            output = proposal
            cap_for_report = torch.zeros_like(reference)
        else:
            if self.image_gate is not None:
                context = torch.nn.functional.normalize(last.mean((2, 3)), dim=1)
                ratio = (p.norm(proposal.detach()) / reference / self.budget).log1p()
                score = self.image_gate(torch.cat((context, ratio[:, None]), dim=1)).squeeze(1)
                cap = cap * (MIN_BUDGET_FRACTION + (1. - MIN_BUDGET_FRACTION) * score.sigmoid())
            local_limit = self.patch_cap * feature
            patch_norm = proposal.norm(dim=1, keepdim=True)
            local = proposal * (local_limit / patch_norm.clamp_min(1e-12)).clamp(max=1.)
            image_norm = p.norm(local)
            output = local * (cap / image_norm.clamp_min(1e-12)).clamp(max=1.)[:, None, None, None]
            cap_for_report = cap / reference
            if self.track and torch.is_grad_enabled():
                patch_over = (patch_norm > local_limit).float().mean()
                image_over = (image_norm > cap).float().mean()
        if self.track and torch.is_grad_enabled():
            with torch.no_grad():
                self.telemetry.append(torch.stack(((p.norm(proposal) / reference).mean(),
                                                   (p.norm(output) / reference).mean(),
                                                   patch_over, image_over, cap_for_report.mean())))
        return output


def build(model, tau):
    torch.manual_seed(v3.SEED)
    a = v6.DepthGatedResidual(model.neck).cpu()
    agg = model.visual.aggregator
    c = v6.BoundedRouter(agg.proj_c.in_channels, agg.boqs, False)
    with torch.no_grad():
        c.scale.fill_(.02)
    adaptive = ResidualBudget(tau, 'adaptive')
    del model.neck
    variants = {}
    for key, (kind, _, _) in ARMS.items():
        b = deepcopy(adaptive) if key in ('ab_adaptive', 'abc') else ResidualBudget(
            tau, 'linear' if kind == 'a' else 'fixed')
        router = deepcopy(c) if kind == 'abc' else None
        arm = v6.JointAdapter(deepcopy(a), b, router, cross_layer=True).cuda().requires_grad_(True)
        parts = ((arm.a, A_LR), (arm.b, B_LR), (arm.c, C_LR))
        groups = [{'params': list(part.parameters()), 'lr': lr} for part, lr in parts
                  if part is not None and any(True for _ in part.parameters())]
        variants[key] = (arm, torch.optim.AdamW(groups, weight_decay=.001), False)
    return variants


base_update = prior.update


def update(model, trial, batch, loss_fn, key, step, targets):
    control = trial[0].b
    control.track = True
    try:
        report = base_update(model, trial, batch, loss_fn, key, step, targets)
        telemetry = torch.stack(control.telemetry).mean(0).tolist()
        report.update(zip(DIAGNOSTICS, telemetry))
        return report
    finally:
        control.telemetry.clear()
        control.track = False


@torch.inference_mode()
def evaluate(model, arms, choice):
    ds, tag, existing, q, g, truth, *_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    path = OUT / f'{tag}.json'
    if path.exists():
        return
    values = {k: np.empty_like(existing) for k in arms}
    capture = p.public.region.selected_features
    for i, (images, ids) in enumerate(DataLoader(ds, batch_size=2, num_workers=4), 1):
        layers = capture(model, images.cuda())
        for k, arm in arms.items():
            values[k][ids.numpy()] = first.readout(model, arm, layers)[0].cpu().numpy()
        if i == 1 or i % 1000 == 0:
            print(tag, 'encoded', int(ids[-1])+1, '/', len(ds), flush=True)
    with np.load(Path('logs/chapter3_joint_v6_structure_seed42') / f'{tag}_hits.npz') as f:
        hits = {'boq': f['boq'], 'v5_joint': f['previous_common'], 'v6_joint': f['abc_shared']}
    hits.update({k: p.evaluation.compact_evaluate(v[g], v[q], truth)[1] for k, v in values.items()})
    pairs = (('boq', 'a'), ('a', 'ab_fixed'), ('a', 'ab_adaptive'),
             ('ab_fixed', 'ab_adaptive'), ('ab_adaptive', 'abc'))
    report = dict(dataset=tag, queries=len(q), versus_boq={k: p.scores(v, hits['boq']) for k,v in hits.items()},
                  paired={b+'_vs_'+a: p.scores(hits[b], hits[a]) for a,b in pairs})
    np.savez_compressed(OUT / f'{tag}_hits.npz', **hits)
    v6.write(path, report)
    print(tag, {k: v['correct'] for k, v in report['versus_boq'].items()}, flush=True)


def main():
    v6.OUT, v6.ARMS, v6.B_WEIGHT, v6.C_WEIGHTS = OUT, ARMS, B_WEIGHT, C_WEIGHTS
    v6.build, v6.evaluate = build, evaluate
    prior.update = update
    # Record the experiment's own source hash when reusing the base runner.
    v6.__file__ = __file__
    v6.main()


if __name__ == '__main__':
    main()
