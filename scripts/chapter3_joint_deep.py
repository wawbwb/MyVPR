"""Give the intermediate A+B descriptor its own retrieval objective in one ABC run."""

import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_gallery as online

v7, v6, prior, v3, first, p = online.v7, online.v6, online.prior, online.v3, online.first, online.p
OUT = Path("logs/chapter3_joint_v10_deep_seed42")
AB_WEIGHT = .55
CLIP_KNEE = .25
online_build = online.build
online_plan = online.create_plan


class SmoothRegionalBudget(online.RegionalBudget):
    def forward(self, last, raw):
        return super().forward(last, CLIP_KNEE * (raw / CLIP_KNEE).tanh())


def build(model, tau):
    arm, _, guard = online_build(model, tau)
    bounded = SmoothRegionalBudget(arm.b.budget).cuda()
    bounded.load_state_dict(arm.b.state_dict())
    arm.b = bounded
    groups = [{"params": list(part.parameters()), "lr": rate}
              for part, rate in zip((arm.a, arm.b, arm.c), online.RATES)]
    optimizer = torch.optim.AdamW(groups, weight_decay=.001)
    return arm, optimizer, guard


def balanced_plan(buckets, ordinary, begin):
    batches = online_plan(buckets, ordinary, begin)
    for i in range(1, len(batches), 6):
        batches[i] = dict(places=ordinary[begin+i]["places"], targets=[])
    return batches


def common_objective(z, reference, labels, coords, loss_fn):
    return first.objective(z, reference, labels, coords, loss_fn) + v3.light_guard(z, reference, labels, coords)


def add_gradients(params, increments):
    with torch.no_grad():
        for param, increment in zip(params, increments):
            if param.grad is None:
                param.grad = increment.detach()
            else:
                param.grad.add_(increment)


def update(model, trial, batch, loss_fn, key, step, targets):
    arm, opt, _ = trial
    packed, reference, coords, labels = batch
    readout = prior.aux.descriptor_pair
    with torch.no_grad():
        pairs = [readout(model, arm, v3.cuda_layers(part), True)[:2] for part in packed]
    final = torch.cat([z for z, _ in pairs]).requires_grad_(True)
    middle = torch.cat([z for _, z in pairs]).requires_grad_(True)

    loss_final = common_objective(final, reference, labels, coords, loss_fn)
    loss_middle = common_objective(middle, reference, labels, coords, loss_fn)
    loss_c, events = online.gallery_loss(final, middle.detach(), labels, coords, targets)
    grad_final, = torch.autograd.grad((1.-AB_WEIGHT)*loss_final, final)
    grad_middle, = torch.autograd.grad(AB_WEIGHT*loss_middle, middle)
    grad_c, = torch.autograd.grad(loss_c, final)
    opt.zero_grad(set_to_none=True)
    arm.b.track = True
    bounds = torch.zeros(2, device=final.device)
    c_params = tuple(arm.c.parameters())
    try:
        chunks = zip(packed, grad_final.split(2), grad_middle.split(2), grad_c.split(2))
        for i, (part, d_final, d_middle, d_c) in enumerate(chunks):
            layers = v3.cuda_layers(part)
            full, _, delta = readout(model, arm, layers, False)
            if step == 1 and i == 0:
                torch.testing.assert_close(full, final[:len(full)], rtol=2e-4, atol=2e-6)
            add_gradients(c_params, torch.autograd.grad(full, c_params, grad_outputs=d_c, retain_graph=True))
            full.backward(d_final)
            # Recompute A+B after the full branch has released its activations.
            arm.b.track = False
            middle_feature, _ = arm.features(layers)
            arm.b.track = True
            middle_output = model.readout(middle_feature)
            if step == 1 and i == 0:
                torch.testing.assert_close(middle_output, middle[:len(middle_output)], rtol=2e-4, atol=2e-6)
            middle_output.backward(d_middle)
            with torch.no_grad():
                last = layers[-1]
                patch = (delta.norm(dim=1) / last.norm(dim=1).clamp_min(1e-12)).max()
                image = (p.norm(delta) / p.norm(last).clamp_min(1e-12)).max()
                bounds = torch.maximum(bounds, torch.stack((patch, image)))
        telemetry = torch.stack(arm.b.telemetry).mean(0).tolist()
    finally:
        arm.b.telemetry.clear()
        arm.b.track = False

    norms = [float(torch.nn.utils.clip_grad_norm_(g["params"], 1., error_if_nonfinite=True))
             for g in opt.param_groups]
    patch, image = bounds.tolist()
    assert patch <= arm.b.patch_cap+1e-6 and image <= arm.b.budget+1e-6
    opt.step()
    report = dict(common=float(loss_final.detach()), loss_middle=float(loss_middle.detach()),
                  loss_c=float(loss_c.detach()), c_events=events, gradients=norms, patch=patch, image=image)
    report.update(zip(v7.DIAGNOSTICS, telemetry))
    return report


def main():
    online.OUT = OUT
    online.build, online.create_plan = build, balanced_plan
    v7.update = update
    # Stage targets and previous comparisons remain in the standard evaluator.
    online.__file__ = __file__
    online.main()


if __name__ == "__main__":
    main()
