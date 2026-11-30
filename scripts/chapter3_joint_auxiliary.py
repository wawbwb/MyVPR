"""Joint training with a region loss for B and an A+B-relative ranking loss for C."""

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
from scripts import chapter3_joint_cumulative as v3
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import tensor_hash
from scripts.train_slgd import code_hash, read, sha, write

p, first, hard = v3.p, v3.first, v3.hard
OUT = Path('logs/chapter3_joint_v4_auxiliary_seed42')
ARMS = {'ab': ('ab', False), 'abc_b_only': ('abc', False), 'abc': ('abc', True)}
B_WEIGHT = .02


@torch.no_grad()
def region_target(packed, ref, coords, labels):
    pool = p.public.region.predictor.regional_features
    tiles = torch.cat([pool(f[-1].cuda().float()) for f in packed])
    positive, negative = hard.masks(labels, coords)
    similarity = ref @ ref.T
    pos = similarity.masked_fill(~positive, -2.).argmax(1)
    neg = similarity.masked_fill(~negative, -2.).argmax(1)
    closest_pos = (tiles @ tiles[pos].transpose(1, 2)).amax(dim=2)
    closest_neg = (tiles @ tiles[neg].transpose(1, 2)).amax(dim=2)
    # Preserve some mass at each tile when cross-view correspondence is uncertain.
    target = .8 * F.softmax((closest_pos-closest_neg)/.12, dim=1) + .2/tiles.shape[1]
    return tiles, target


def b_loss(arm, tiles, target):
    log_probs = F.log_softmax(arm.b.scorer(tiles).squeeze(-1)/.2, dim=1)
    return F.kl_div(log_probs, target, reduction='batchmean')


def c_loss(final, base, labels, coords):
    positive, negative = hard.masks(labels, coords)
    base_scores = base @ base.T
    pos = base_scores.masked_fill(~positive, -2.).argmax(1)
    neg = base_scores.masked_fill(~negative, -2.).argmax(1)
    idx = torch.arange(len(base), device=base.device)
    old = base_scores[idx, pos] - base_scores[idx, neg]
    new = (final*final[pos]).sum(1) - (final*final[neg]).sum(1)
    # Repair tight pairs under the current AB rather than the original BoQ ranking.
    need = old < .10
    repair = (F.softplus((.02-new)/.035)*need).sum()/need.sum().clamp_min(1)
    safe = (old > 0.) & (old < .16)
    protect = (F.relu(old.clamp(max=.04)-new)*safe).sum()/(.035*safe.sum().clamp_min(1))
    drift = (final-base).square().sum(1).mean()
    return .18*repair + .15*protect + .25*drift, int(need.sum())


def descriptor_pair(model, arm, layers, also_base):
    enhanced, residual = arm.features(layers)
    if arm.c is None:
        return model.readout(enhanced), None, residual
    final = p.public.c.read(model.visual.aggregator, enhanced, arm.c)
    base = model.readout(enhanced) if also_base else None
    return final, base, residual


def update(model, trial, batch, supervision, loss_fn, use_c, verify):
    arm, opt, _ = trial
    packed, ref, coords, labels = batch
    with torch.no_grad():
        pairs = [descriptor_pair(model, arm, v3.cuda_layers(chunk), use_c)[:2] for chunk in packed]
        final = torch.cat([z for z, _ in pairs])
        base = torch.cat([z for _, z in pairs]) if use_c else None
    final.requires_grad_(True)
    common = first.objective(final, ref, labels, coords, loss_fn) + v3.light_guard(final, ref, labels, coords)
    common_grad, = torch.autograd.grad(common, final)
    if use_c:
        auxiliary_c, near = c_loss(final, base, labels, coords)
        c_gradient, = torch.autograd.grad(auxiliary_c, final)
        routed = tuple(arm.c.parameters())
    else:
        auxiliary_c, near, c_gradient, routed = None, 0, torch.zeros_like(common_grad), ()
    opt.zero_grad(set_to_none=True)
    bounds = torch.zeros(2, device='cuda')
    c_gradient_norm = 0.
    for i, (features, common_z, special_z) in enumerate(zip(packed, common_grad.split(2), c_gradient.split(2))):
        layers = v3.cuda_layers(features)
        z, _, delta = descriptor_pair(model, arm, layers, False)
        if verify and i == 0:
            torch.testing.assert_close(z, final[:len(z)], rtol=2e-4, atol=2e-6)
        if routed:
            # Route just this VJP to C parameters, leaving A and B untouched.
            local = torch.autograd.grad(z, routed, grad_outputs=special_z, retain_graph=True)
            with torch.no_grad():
                for parameter, value in zip(routed, local):
                    if parameter.grad is None:
                        parameter.grad = value.detach()
                    else:
                        parameter.grad.add_(value.detach())
                if verify:
                    a_and_b = tuple(arm.a.parameters())+tuple(arm.b.parameters())
                    if i == 0:
                        assert all(x.grad is None for x in a_and_b)
                    c_gradient_norm += float(torch.stack([v.norm().square() for v in local]).sum().sqrt())
        z.backward(common_z)
        with torch.no_grad():
            f = layers[-1]
            patch = (delta.norm(dim=1)/f.norm(dim=1).clamp_min(1e-12)).max()
            image = (p.norm(delta)/p.norm(f).clamp_min(1e-12)).max()
            bounds = torch.maximum(bounds, torch.stack((patch, image)))
    auxiliary_b = b_loss(arm, *supervision)
    (B_WEIGHT*auxiliary_b).backward()
    norms = [float(torch.nn.utils.clip_grad_norm_(g['params'], 1., error_if_nonfinite=True)) for g in opt.param_groups]
    peak_patch, peak_image = bounds.tolist()
    assert peak_patch <= first.PATCH_CAP+1e-6 and peak_image <= arm.b.budget+1e-6
    assert bool(common.isfinite()) and bool(auxiliary_b.isfinite())
    opt.step()
    return dict(common=float(common.detach()), b_kl=float(auxiliary_b.detach()),
                c_loss=float(auxiliary_c.detach()) if use_c else None, c_near=near,
                c_aux_gradient_first=c_gradient_norm if use_c and verify else None,
                gradients=norms, patch=peak_patch, image=peak_image)


@torch.no_grad()
def probe(model, trials, bank, schedule):
    records = {k: [[], [], []] for k in trials}
    for group in schedule:
        for pair in group:
            batch = v3.pack(bank, pair)
            packed, ref, coords, labels = batch
            tiles, target = region_target(*batch)
            pos, neg = hard.masks(labels, coords)
            for key, arm in trials.items():
                logits = arm.b.scorer(tiles).squeeze(-1)
                records[key][0].append(float(b_loss(arm, tiles, target)))
                records[key][1].append(float((logits.argmax(1)==target.argmax(1)).float().mean()))
                if arm.c is not None:
                    readouts = [descriptor_pair(model, arm, v3.cuda_layers(f), True) for f in packed]
                    after = torch.cat([r[0] for r in readouts])
                    before = torch.cat([r[1] for r in readouts])
                    old = hard.margin(before, pos, neg)
                    now = hard.margin(after, pos, neg)
                    close = old.abs()<.12
                    records[key][2].extend((now-old)[close].cpu().tolist())
    return {name: dict(region_kl=float(np.mean(kl)), top_cell_agreement=float(np.mean(top)),
                       c_mean_margin_delta=float(np.mean(margin)) if margin else None,
                       c_near_queries=len(margin)) for name, (kl,top,margin) in records.items()}


def train(model, trials, bank, schedule):
    path = OUT/'training.pt'
    step, trace = 0, []
    if path.exists():
        state = torch.load(path, weights_only=True, map_location='cpu')
        step, trace = state['step'], state['trace']
        for name, (arm, opt, _) in trials.items():
            arm.load_state_dict(state['weights'][name])
            opt.load_state_dict(state['optimizer'][name])
    loss = first.VPRLossFunction().cuda()
    for i, places in enumerate(schedule[step:], step+1):
        batch = v3.pack(bank, places)
        supervision = region_target(*batch)
        row = {name: update(model, trial, batch, supervision, loss, ARMS[name][1], i==1)
               for name, trial in trials.items()}
        trace.append(row)
        if i==1 or i%32==0 or i==len(schedule):
            print('joint module losses',i,'/',len(schedule),row,flush=True)
            v3.save_atomic(path, dict(step=i, trace=trace, weights={k: t[0].state_dict() for k,t in trials.items()},
                                      optimizer={k: t[1].state_dict() for k,t in trials.items()}))
    write(OUT/'train.json', dict(steps=len(schedule), trace=trace))


@torch.inference_mode()
def evaluate(model, arms, choice):
    data, tag, archived, q, g, truth, *_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    path = OUT/f'{tag}.json'
    if path.exists():
        return
    banks = {name: np.empty_like(archived) for name in arms}
    for i, (images, ids) in enumerate(DataLoader(data, batch_size=2, num_workers=4), 1):
        layers = p.public.region.selected_features(model, images.cuda())
        for name, arm in arms.items():
            banks[name][ids.numpy()] = first.readout(model, arm, layers)[0].cpu().numpy()
        if i==1 or i%1000==0:
            print(tag,'encoded',int(ids[-1])+1,'/',len(data),flush=True)
    with np.load(v3.OUT/f'{tag}_hits.npz') as old:
        hits = {'boq': old['boq'], 'a': old['a'], 'shared_ab': old['ab'], 'shared_abc': old['abc']}
    hits.update({k:p.evaluation.compact_evaluate(v[g],v[q],truth)[1] for k,v in banks.items()})
    report = dict(dataset=tag, queries=len(q), versus_boq={k:p.scores(v,hits['boq']) for k,v in hits.items()},
                  cumulative={b:dict(control=a, **p.scores(hits[b],hits[a])) for a,b in (('boq','a'),('a','ab'),('ab','abc'))},
                  supervision={b:dict(control=a, **p.scores(hits[b],hits[a]))
                               for a,b in (('shared_ab','ab'),('shared_abc','abc_b_only'),('abc_b_only','abc'))})
    np.savez_compressed(path.with_name(f'{tag}_hits.npz'),**hits)
    write(path,report)
    print(tag,{k:v['correct'] for k,v in report['versus_boq'].items()},flush=True)


def main():
    os.chdir(ROOT)
    s = p.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 1840*1024**2:
        raise RuntimeError('Need 1840 MiB free after CUDA initialization')
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    recipe = read(v3.OUT/'recipe.json')
    assert recipe['settings']=='balanced_light_guard' and len(recipe['fit'])==v3.TOTAL_STEPS
    src = v3.OUT/'bank'
    complete = read(src/'complete.json')
    assert complete['places']==v3.POOL+v3.MONITOR and complete['images']==4*(v3.POOL+v3.MONITOR)
    bank = (tuple(np.load(src/f'l{k}.npy',mmap_mode='r') for k in (8,10,12)), np.load(src/'boq.npy'), np.load(src/'gps.npy'))
    args = s.rules.settings(True)
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        open_contract(OUT,dict(code=code_hash(Path(__file__)), previous=code_hash(Path(v3.__file__)),
                               source_recipe=sha(v3.OUT/'recipe.json'), source_bank=sha(src/'complete.json'),
                               seed=v3.SEED, B_weight=B_WEIGHT, arms={k:list(x) for k,x in ARMS.items()}),resume=True)
        model = s.intervention.complement.make_adapter(s.rules.author(args),.025)
        model.eval().requires_grad_(False)
        model.fusion_layers=(8,10,12)
        frozen = tensor_hash(model.visual)
        initial = v3.initial_arm(model,recipe['tau'])
        trials = {name:v3.build(initial,recipe['settings'],kind) for name,(kind,_) in ARMS.items()}
        train(model,trials,bank,recipe['fit'])
        assert tensor_hash(model.visual)==frozen
        prior_weights = torch.load(v3.OUT/'training.pt',weights_only=True,map_location='cpu')
        prior = {name:v3.build(initial,recipe['settings'],kind)[0] for name,kind in (('shared_ab','ab'),('shared_abc','abc'))}
        for name,arm in prior.items():
            arm.load_state_dict(prior_weights[name.removeprefix('shared_')]['weights'])
        arms={name:t[0].eval() for name,t in trials.items()}
        for arm in prior.values():
            arm.eval()
        dev=probe(model,{**prior,**arms},bank,read(v3.OUT/'schedule.json')['monitor'])
        write(OUT/'gsv_diagnostic.json',dev)
        print('GSV independent diagnostic',dev,flush=True)
        del prior,prior_weights,trials,bank
        torch.cuda.empty_cache()
        for choice in p.DATASETS:
            evaluate(model,arms,choice)


if __name__=='__main__':
    main()
