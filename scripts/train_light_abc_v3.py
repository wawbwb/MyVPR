"""B-only causal controls, four-gallery GSV gates, conditional formal run."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.official_boq import load_official
from src.models.light_abc_vpr import frozen_readout
from src.models.light_abc_v2 import LightABCV2
from src.models.light_abc_v3 import LightABCV3, B_MODES, regional_kl
from scripts.train_light_abc_v2 import ObjectiveV2, haversine, gradients
from scripts.train_light_abc_vpr import read, write, tensor_hash, sha, open_cache, pack, lr_factor, save_checkpoint, CACHE, SCHEDULE, GPU
from scripts.audit_light_abc_v3 import check_metadata

OUT = Path('logs/chapter3_light_abc_v3')
B_ARMS = {'a_ref': ('a', 'none', 42), 'ab_amp_ctrl': ('ab', 'uniform_amp_ctrl', 42),
          'ab_pixel_l2match': ('ab', 'pixel_l2match', 42), 'ab_region_l2match': ('ab', 'region_l2match', 42),
          'ab_region_guided': ('ab', 'region_guided', 42)}
SMOKE_ARMS = dict(B_ARMS, abc_pixel=('abc', 'pixel_l2match', 42),
                 abc_region=('abc', 'region_l2match', 42), abc_guided=('abc', 'region_guided', 42))
SOURCES = ('src/models/light_abc_v3.py', 'scripts/train_light_abc_v3.py', 'scripts/run_light_abc_v3.py',
           'scripts/report_light_abc_v3.py', 'scripts/check_light_abc_v3.py', 'scripts/check_light_abc_v3_galleries.py', 'scripts/audit_light_abc_v3.py',
           'src/models/light_abc_vpr.py', 'src/models/light_abc_v2.py', 'src/models/official_boq.py',
           'scripts/train_light_abc_vpr.py', 'scripts/train_light_abc_v2.py')


def registry():
    return dict(version=3, sources={p: sha(ROOT/p) for p in SOURCES},
        b_arms={n: list(v) for n, v in B_ARMS.items()}, steps=1536, seed=42,
        cache_contract=sha(CACHE/'contract.json'), schedule_sha256=sha(SCHEDULE),
        fixed=dict(A='unchanged v2 MLGA', C='unchanged v2 c12_bounded', loss='v2 main retrieval without gate_loss',
                   learning_rates=[3e-4, 6e-4, 5e-4], weight_decay=.001, global_clip=1.,
                   warmup_steps=77, final_lr_fraction=.2, ema=.995, bias_corrected=True, c_to_ab_ste=.15),
        b=dict(base_patch_cap=.036, base_multiplier=.5, budget=.022, amplitude_control=1.328,
               adaptive_patch_cap=.024, modulation_range=[.7, 1.3], match_epsilon=1e-12,
               region_grid=6, region_init_seed_offset=31003, kl_temperature=.5, kl_gradient_budget=.25,
               guided_vs_unguided='identical structure and initial tensors; only KL changes'),
        baseline=dict(initial='exact v2 a_v2 A and same seed C', final_reference='logs/chapter3_light_abc_v2/pilot/a_v2_final.pt',
                      atol=1e-7, rtol=1e-6, require_before_b_selection=True),
        gsv=dict(gallery='4224 places, each of views0/1/2/3 separately',
                 queries='remaining3 views of last128 places per gallery, 4*384=1536',
                 order='gallery view ascending; held-place ascending; query-view ascending',
                 margin='positive sameplace minus max differentplace GPS>=50m negative',
                 boundary='lowest256 frozenBoQ margins separately pergrid, stable sort',
                 worst10='lowest154 frozenBoQ margin indices, fixed for all candidates; own-tail CVaR154 separately logged',
                 subset='gallery view0 n384, boundary64 for v2 compatibility',
                 selection_weights='online fixed1536 only, never EMA'),
        b_gate=dict(r1_both_ge_a_and_boq=True, boundary23_gt_a=True, worst23_drop_max=.0001,
                    safety_reference='a_ref positive-margin queries', safety_drop=.008, safety_both_max=.01,
                    score='(boundary23-A23)+.5*(boundary20-A20)+.5*(worst23-Aworst23)',
                    candidates=['pixel_l2match', 'region_l2match', 'region_guided'],
                    tie='fewer actual trainable parameters then pixel, region_l2match, region_guided'),
        c_gate=dict(cosine23_max=.030, r1_both_ge_selected_ab_and_a=True, boundary23_gt_selected_ab=True,
                    safety_reference='selected_ab positive-margin queries', safety_drop=.008, safety23_max=.015),
        no_candidate='Stop immediately after B gate; do not train ABC or read public data',
        c_failure='Stop before formal and public data',
        energy_scope='Strict matching before additional local bound; separately audit post-local and final amplitude',
        zero_energy_ratio='Both vectors exactly zero -> reported ratio1 by continuity/convention',
        gradient_health='Nonzero per active layer, not every scalar; spatial centering cancels final score bias',
        public_policy='Only after both gates and all five fresh formal arms at1536; report online andEMA, never select publicly')


class ObjectiveV3(ObjectiveV2):
    @torch.no_grad()
    def diagnostics(self, z, reference, pos, neg, slack):
        target = self.margin(reference.detach(), pos, neg)
        current = self.margin(z.detach(), pos, neg)
        valid = pos.any(1) & neg.any(1) & (target > 0)
        terms = F.relu(target-slack-current)[valid]
        return dict(hinge=float(terms.mean()) if len(terms) else 0.,
            hinge_active=bool((terms > 0).any()) if len(terms) else False,
            hinge_query_active=float((terms > 0).float().mean()) if len(terms) else 0.,
            anchor=float(self.anchor(z.detach(), reference.detach())))

    def __call__(self, out, reference, labels, pos, neg):
        # Delegate numerical branch computation to the unmodified v2 method.
        ab = self.branch(out['z_ab'], reference, labels, pos, neg)
        ad = self.diagnostics(out['z_ab'], reference, pos, neg, .004)
        pieces = dict(ab=float(ab.detach()), **{'ab_branch_'+k: v for k, v in ad.items()})
        if out['z_abc'] is None:
            return ab, pieces
        abc = self.branch(out['z_abc'], reference, labels, pos, neg)
        hinge = self.nondegrade(out['z_abc'], out['z_ab'].detach(), pos, neg, slack=.003)
        anchor = self.anchor(out['z_abc'], out['z_ab'].detach())
        protect = hinge+.05*anchor
        cd = self.diagnostics(out['z_abc'], reference, pos, neg, .004)
        pd = self.diagnostics(out['z_abc'], out['z_ab'], pos, neg, .003)
        pieces.update(abc=float(abc.detach()), protect=float(protect.detach()),
                      protect_hinge=float(hinge.detach()), protect_hinge_active=pd['hinge_active'],
                      protect_hinge_query_active=pd['hinge_query_active'], protect_anchor=float(anchor.detach()))
        pieces.update({'abc_branch_'+k: v for k, v in cd.items()})
        return .5*ab+.5*abc+.30*protect, pieces


def create_arm(agg, kind, mode, seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = LightABCV3(agg, kind, mode, seed).cuda().train()
    assert model.parameter_counts()['total'] < 300000
    groups = []
    for module, rate in ((model.a, 3e-4), (model.b, 6e-4), (model.c, 5e-4)):
        params = list(module.parameters()) if module is not None else []
        if params: groups.append(dict(params=params, lr=rate, initial_lr=rate))
    return model, torch.optim.AdamW(groups, weight_decay=.001)


@torch.no_grad()
def safety(out, last, mode):
    norm = last.norm(dim=1).clamp_min(1e-12)
    patch = out['delta'].norm(dim=1)/norm
    image = out['delta'].flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1).clamp_min(1e-12)
    cap = .018 if mode == 'none' else .036 if mode == 'uniform_amp_ctrl' else .024
    assert torch.isfinite(out['delta']).all() and patch.max() <= cap+2e-7 and image.max() <= .022+2e-7
    match = out['energy_match_ratio']; modulation = out['gate']
    if mode in B_MODES[2:]:
        assert (match-1).abs().max() < 1e-5, float((match-1).abs().max())
        assert modulation.min() >= .7-1e-7 and modulation.max() <= 1.3+1e-7
    else:
        expected = 1. if mode == 'none' else 1.328
        assert torch.equal(modulation, torch.full_like(modulation, expected))
    qmax = float(out['query_relative_shift'].max()) if out['z_abc'] is not None else 0.
    assert qmax <= .025+3e-7
    if out['z_abc'] is not None: assert out['attention_bias_max'] <= .25+1e-7
    return dict(patch_ratio_max=float(patch.max()), patch_ratio_spatial_std=float(patch.flatten(1).std(1, unbiased=False).mean()),
        image_ratio_max=float(image.max()), image_ratio_mean=float(image.mean()),
        energy_match_ratio_mean=float(match.mean()), energy_match_max_error=float((match-1).abs().max()),
        post_local_energy_ratio_mean=float(out['post_local_energy_ratio'].mean()), final_energy_ratio_mean=float(out['final_energy_ratio'].mean()),
        m_rms_mean=float(modulation.flatten(1).square().mean(1).sqrt().mean()),
        m_mean=float(modulation.mean()), m_spatial_std=float(modulation.flatten(1).std(1, unbiased=False).mean()),
        image_scale_mean=float(out['image_scale'].mean()), query_relative_shift_max=qmax)


def guided_loss(retrieval, out, reference, pos, neg, model, check_isolation=False):
    kl = regional_kl(out, reference, pos, neg)
    params = tuple(model.b.parameters())
    ret_grad = torch.autograd.grad(retrieval, params, retain_graph=True)
    kl_grad = torch.autograd.grad(kl, params, retain_graph=True)
    nr = torch.stack([g.square().sum() for g in ret_grad]).sum().sqrt().detach()
    nk = torch.stack([g.square().sum() for g in kl_grad]).sum().sqrt().detach()
    coefficient = (.25*nr/(nk+1e-12)).clamp(max=1).detach()
    ratio = torch.where(nr > 0, coefficient*nk/nr.clamp_min(1e-30), torch.zeros_like(nr))
    assert torch.isfinite(kl) and ratio <= .25+1e-6
    if check_isolation:
        other = tuple(model.a.parameters())+(tuple(model.c.parameters()) if model.c is not None else ())
        assert all(g is None for g in torch.autograd.grad(kl, other, allow_unused=True, retain_graph=True))
    return retrieval+coefficient*kl, dict(kl_loss=float(kl.detach()), kl_coefficient=float(coefficient),
        b_ret_grad_norm=float(nr), b_kl_grad_norm=float(nk), b_kl_scaled_grad_norm=float(coefficient*nk), b_kl_to_ret_ratio=float(ratio))


@torch.no_grad()
def zero_start(agg, banks):
    results = {}; states = {}
    for name, spec in SMOKE_ARMS.items():
        model, _ = create_arm(agg, *spec)
        states[name] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        record = dict(parameters=model.parameter_counts())
        for grid in (20, 23):
            maps = tuple(torch.from_numpy(np.array(a[16384:16386], copy=True)).cuda().float() for a in banks[grid][0])
            ref = frozen_readout(agg, maps[1]); out = model(maps, agg, return_aux=True)
            safety(out, maps[1], model.b_mode)
            assert out['delta'].count_nonzero() == 0
            error = {}
            for key in ('z_ab', 'z_abc'):
                z = out[key]
                if z is None: continue
                assert z.shape == (2, 12288)
                torch.testing.assert_close(z.norm(dim=-1), torch.ones(2, device='cuda'), atol=1e-6, rtol=0)
                error[key] = float((z-ref).abs().max()); assert error[key] < 1e-6
            record[str(grid)] = error
        results[name] = record
    torch.manual_seed(42); original_a = LightABCV2(agg, 'a').state_dict()
    assert all(torch.equal(v.cpu(), states['a_ref'][k]) for k, v in original_a.items())
    torch.manual_seed(42); original_abc = LightABCV2(agg, 'abc', 'c12_bounded').state_dict()
    for name, state in states.items():
        assert all(torch.equal(v, states['a_ref'][k]) for k, v in state.items() if k.startswith('a.'))
        assert all(torch.equal(v, original_abc[k].cpu()) for k, v in state.items() if k.startswith('c.'))
    region = states['ab_region_l2match']; guided = states['ab_region_guided']
    assert region.keys() == guided.keys() and all(torch.equal(region[k], guided[k]) for k in region)
    results['initial_A_C_v2_exact'] = True; results['region_guided_initial_exact'] = True
    torch.cuda.empty_cache()
    return results


def baseline_check(directory):
    old = torch.load(ROOT/'logs/chapter3_light_abc_v2/pilot/a_v2_final.pt', map_location='cpu', weights_only=True)
    new = torch.load(directory/'a_ref_final.pt', map_location='cpu', weights_only=True)
    result = {}
    for branch in ('online', 'ema'):
        exact = all(torch.equal(old[branch][k], new[branch][k]) for k in old[branch])
        close = all(torch.allclose(old[branch][k], new[branch][k], atol=1e-7, rtol=1e-6) for k in old[branch])
        result[branch] = dict(exact_tensor_equal=exact, high_precision_equal=close,
            max_abs=max(float((old[branch][k]-new[branch][k]).abs().max()) for k in old[branch]))
    result['passed'] = all(v['high_precision_equal'] for v in result.values())
    write(OUT/'baseline_reproduction.json', result)
    assert result['passed'], 'A-reference drift: stop before B selection'


def smoke_baseline_control(agg, banks, plan, actual):
    from scripts.train_light_abc_v2 import create_arm as original_create
    original, optimizer = original_create(agg, 'a', None, 42)
    objective = ObjectiveV2()
    for step, row in enumerate(plan[:3], 1):
        grid = 20 if step == 3 else row['size']
        maps, labels, pos, neg = pack(banks, row['places'], grid)
        with torch.no_grad(): ref = frozen_readout(agg, maps[1])
        for group in optimizer.param_groups: group['lr'] = group['initial_lr']*lr_factor(step)
        optimizer.zero_grad(set_to_none=True)
        output = original(maps, agg, return_aux=True)
        loss, _ = objective(output, ref, labels, pos, neg, False)
        loss.backward(); torch.nn.utils.clip_grad_norm_(original.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    original_state, actual_state = original.state_dict(), actual.state_dict()
    equal = all(torch.equal(original_state[k], actual_state[k]) for k in original_state)
    write(OUT/'smoke/baseline_three_step.json', dict(exact_tensor_equal=equal, steps=3,
          comparison='v2 a_v2 original trainer/objective versus v3 a_ref after same smoke batches'))
    assert equal, 'Three-step baseline update drift'


def train(visual, banks, plan, phase, directory, arms, resume):
    pairs = {n: create_arm(visual.aggregator, *v) for n, v in arms.items()}
    models = {n: v[0] for n, v in pairs.items()}; opts = {n: v[1] for n, v in pairs.items()}
    emas = {n: {k: torch.zeros_like(v) for k, v in m.state_dict().items()} for n, m in models.items()}
    checkpoint = directory/'training.pt'; start = 0
    if resume and checkpoint.exists():
        assert phase != 'smoke'
        state = torch.load(checkpoint, weights_only=True, map_location='cuda'); start = state['step']
        assert set(state['weights']) == set(models)
        for name, model in models.items():
            model.load_state_dict(state['weights'][name]); opts[name].load_state_dict(state['optimizers'][name])
        emas = state['ema_accumulators']; torch.set_rng_state(state['rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        logfile = directory/'train.jsonl'
        lines = logfile.read_text().splitlines()
        discarded = [s for s in lines if json.loads(s)['step'] > start]
        if discarded:
            (directory/f'recovery_uncheckpointed_{time.time_ns()}.jsonl').write_text('\n'.join(discarded)+'\n')
            logfile.write_text('\n'.join(s for s in lines if json.loads(s)['step'] <= start)+'\n')
    elif checkpoint.exists(): raise FileExistsError('Use --resume; never overwrite existing training')
    total = 3 if phase == 'smoke' else 1536; objective = ObjectiveV3(); health = {}; started = time.time()
    with (directory/'train.jsonl').open('a', buffering=1) as log:
        for step in range(start+1, total+1):
            tick = time.time(); row = plan[step-1]
            grid = 20 if phase == 'smoke' and step == 3 else row['size']
            maps, labels, pos, neg = pack(banks, row['places'], grid)
            with torch.no_grad(): reference = frozen_readout(visual.aggregator, maps[1])
            entry = dict(step=step, grid=grid, arms={})
            for name, model in models.items():
                opt = opts[name]
                for group in opt.param_groups: group['lr'] = group['initial_lr']*lr_factor(step)
                opt.zero_grad(set_to_none=True)
                out = model(maps, visual.aggregator, return_aux=True)
                diagnostics = safety(out, maps[1], model.b_mode)
                retrieval, pieces = objective(out, reference, labels, pos, neg)
                total_loss = retrieval
                if model.b_mode == 'region_guided':
                    total_loss, auxiliary = guided_loss(retrieval, out, reference, pos, neg, model, phase == 'smoke' and step == 2)
                    pieces.update(auxiliary)
                if phase == 'smoke' and step == 2 and model.c is not None:
                    probe = objective.branch(out['z_abc'], reference, labels, pos, neg)
                    gs, gc = torch.autograd.grad(probe, (out['enhanced'], out['enhanced_for_c']), retain_graph=True)
                    torch.testing.assert_close(gs, .15*gc, atol=1e-10, rtol=1e-5)
                    assert gs.norm() > 0 and torch.isfinite(gs).all()
                    health[name+'_STE'] = dict(ratio=float(gs.norm()/gc.norm()))
                assert torch.isfinite(total_loss)
                total_loss.backward()  # One joint backward, including budgeted KL if enabled.
                if phase == 'smoke': health[f'{name}_step{step}'] = gradients(model, step)
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for key, value in model.state_dict().items(): emas[name][key].mul_(.995).add_(value, alpha=.005)
                entry['arms'][name] = dict(loss=float(total_loss.detach()), retrieval_loss=float(retrieval.detach()),
                    grad_norm=float(grad), **pieces, **diagnostics)
                del out, retrieval, total_loss
            torch.cuda.synchronize(); entry['seconds'] = time.time()-tick
            entry['peak_gpu_mib'] = torch.cuda.max_memory_allocated()/1024**2
            log.write(json.dumps(entry, allow_nan=False)+'\n')
            if step <= 3 or step % 16 == 0:
                print(json.dumps(dict(phase=phase, step=step, elapsed=round(time.time()-started, 1), seconds=round(entry['seconds'], 2),
                    losses={k: round(v['loss'], 6) for k, v in entry['arms'].items()}, peak_mib=round(entry['peak_gpu_mib']))), flush=True)
            if step % 32 == 0 or step == total: save_checkpoint(checkpoint, models, opts, emas, step)
            del maps, reference, labels, pos, neg
    if phase == 'smoke':
        write(directory/'gradient_health.json', health); return models, {}
    averages = {}
    for name, model in models.items():
        model.eval(); ema = deepcopy(model).eval()
        ema.load_state_dict({k: v/(1-.995**1536) for k, v in emas[name].items()}); averages[name+'_ema'] = ema
        path = directory/(name+'_final.pt')
        if not path.exists(): torch.save(dict(step=1536, spec=arms[name], online={k: v.cpu() for k, v in model.state_dict().items()},
                                             ema={k: v.cpu() for k, v in ema.state_dict().items()}), path)
    write(directory/'training_complete.json', dict(step=1536, arms=list(arms)))
    return models, averages


@torch.inference_mode()
def all_galleries(values, gps):
    margins = []; hits = []; tops = []; queries = []; views = []
    for view in range(4):
        qviews = np.asarray([v for v in range(4) if v != view])
        qids = (np.arange(4096, 4224)[:, None]*4+qviews[None]).reshape(-1)
        gallery = torch.from_numpy(np.array(values[view::4], copy=True)).cuda()
        query = torch.from_numpy(np.array(values[qids], copy=True)).cuda()
        scores = query@gallery.T
        labels = qids//4; truth = torch.as_tensor(labels, device='cuda')
        distance = haversine(gps[qids], gps[view::4])
        neg = torch.from_numpy((distance >= 50) & (labels[:, None] != np.arange(4224)[None])).cuda()
        margin = scores[torch.arange(384, device='cuda'), truth]-scores.masked_fill(~neg, -torch.inf).max(1).values
        assert torch.isfinite(margin).all()
        top = scores.topk(20, dim=1).indices
        hit = torch.stack([(top[:, :k] == truth[:, None]).any(1) for k in (1, 5, 10, 20)], dim=1)
        margins.append(margin.cpu().numpy()); hits.append(hit.cpu().numpy()); tops.append(top.cpu().numpy())
        queries.append(qids); views.append(np.full(384, view))
    return dict(margin=np.concatenate(margins), hits=np.concatenate(hits), top20=np.concatenate(tops),
                query_ids=np.concatenate(queries), gallery_views=np.concatenate(views))


def summaries(raw, base, a_reference, ab_reference=None):
    boundary = np.argsort(base['margin'], kind='stable')[:256]
    worst = np.argsort(base['margin'], kind='stable')[:154]
    margin = raw['margin']; hit = raw['hits']
    def degrade(reference):
        mask = reference['margin'] > 0
        damage = (reference['margin']-margin)[mask] > .008
        return dict(rate=float(damage.mean()), damaged=int(damage.sum()), safe_count=int(mask.sum()))
    result = dict(queries=1536, r1=int(hit[:, 0].sum()), counts=hit.sum(0).tolist(), recall=(hit.mean(0)*100).tolist(),
        mean_margin=float(margin.mean()), boundary256_margin=float(margin[boundary].mean()),
        worst10_margin=float(margin[worst].mean()), candidate_worst10_margin=float(np.sort(margin)[:154].mean()),
        safety_vs_a=degrade(a_reference), safety_vs_boq=degrade(base))
    if ab_reference is not None: result['safety_vs_selected_ab'] = degrade(ab_reference)
    subset = raw['gallery_views'] == 0
    b64 = np.argsort(base['margin'][subset], kind='stable')[:64]
    result['gview0'] = dict(queries=384, r1=int(hit[subset, 0].sum()),
        mean_margin=float(margin[subset].mean()), boundary64_margin=float(margin[subset][b64].mean()),
        worst10_margin=float(np.sort(margin[subset])[:39].mean()))
    return result


def raw_from_npz(path, name):
    with np.load(path) as data:
        return {k: data[name+'_'+k].copy() for k in ('margin', 'hits', 'top20', 'query_ids', 'gallery_views')}


@torch.inference_mode()
def evaluate_gsv(visual, banks, models, directory, phase):
    results = {}; diagnostic_all = {}; grids_raw = {}
    for grid in (23, 20):
        names = ['boq', *models]
        if phase == 'pilot_c': names += ['abc_pilot_own_ab']
        values = {n: np.empty((16896, 12288), np.float32) for n in names}
        diagnostic = {n: {} for n in models}
        def add(name, key, value):
            diagnostic[name].setdefault(key, []).append(value.detach().float().reshape(-1).cpu().numpy())
        for begin in range(0, 16896, 16):
            maps = tuple(torch.from_numpy(np.array(x[begin:begin+16], copy=True)).cuda().float() for x in banks[grid][0])
            values['boq'][begin:begin+16] = frozen_readout(visual.aggregator, maps[1]).cpu().numpy()
            for name, model in models.items():
                out = model(maps, visual.aggregator, return_aux=True)
                z = out['z_abc'] if out['z_abc'] is not None else out['z_ab']
                values[name][begin:begin+16] = z.cpu().numpy()
                if phase == 'pilot_c': values['abc_pilot_own_ab'][begin:begin+16] = out['z_ab'].cpu().numpy()
                if begin >= 16384:
                    image = out['delta'].flatten(1).norm(dim=1)/maps[1].flatten(1).norm(dim=1).clamp_min(1e-12)
                    patch = out['delta'].norm(dim=1)/maps[1].norm(dim=1).clamp_min(1e-12)
                    add(name, 'image_ratio', image)
                    add(name, 'patch_ratio_spatial_std', patch.flatten(1).std(1, unbiased=False))
                    add(name, 'energy_match_ratio', out['energy_match_ratio'])
                    add(name, 'post_local_energy_ratio', out['post_local_energy_ratio'])
                    add(name, 'final_energy_ratio', out['final_energy_ratio'])
                    add(name, 'm_rms', out['gate'].flatten(1).square().mean(1).sqrt())
                    add(name, 'm_spatial_std', out['gate'].flatten(1).std(1, unbiased=False))
                    add(name, 'image_scale', out['image_scale'])
                    if out['z_abc'] is not None:
                        add(name, 'query_relative_shift', out['query_relative_shift'])
                        add(name, 'abc_vs_own_ab_cosine_distance', (1-F.cosine_similarity(out['z_abc'], out['z_ab'])).clamp_min(0))
                del out
            if begin % (16*100) == 0: print(f'{phase} GSV grid{grid}: {begin}/16896 images, four galleries', flush=True)
        raws = {name: all_galleries(array, banks[grid][1]) for name, array in values.items()}
        base = raws['boq']; ab_reference = None
        if phase == 'pilot_b': a_reference = raws['a_ref']
        else:
            path = OUT/'pilot/b_controls'/f'gsv_grid{grid}.npz'
            a_reference = raw_from_npz(path, 'a_ref')
            selected = read(OUT/'b_selection.json')['selected_arm']
            ab_reference = raw_from_npz(path, selected)
            previous_base = raw_from_npz(path, 'boq')
            for key in ('query_ids', 'gallery_views', 'hits', 'margin'):
                np.testing.assert_array_equal(previous_base[key], base[key])
        metrics = {name: summaries(raw, base, a_reference, ab_reference) for name, raw in raws.items()}
        for name, stats in diagnostic.items():
            metrics[name]['diagnostics'] = {}
            for key, chunks in stats.items():
                x = np.concatenate(chunks)
                metrics[name]['diagnostics'][key] = dict(mean=float(x.mean()), maximum=float(x.max()),
                    minimum=float(x.min()), p95=float(np.quantile(x, .95)))
        arrays = {name+'_'+key: x for name, raw in raws.items() for key, x in raw.items()}
        arrays['boundary256_indices'] = np.argsort(base['margin'], kind='stable')[:256]
        arrays['worst10_boq_indices'] = np.argsort(base['margin'], kind='stable')[:154]
        np.savez_compressed(directory/f'gsv_grid{grid}.npz', **arrays)
        write(directory/f'gsv_grid{grid}.json', metrics)
        results[str(grid)] = metrics
        del values, raws
    logs = [json.loads(s) for s in (directory/'train.jsonl').read_text().splitlines()]
    assert [x['step'] for x in logs] == list(range(1, 1537))
    tail = {}
    for name, model in models.items():
        keys = logs[-1]['arms'][name]
        tail[name] = {k: float(np.mean([entry['arms'][name][k] for entry in logs[-128:]])) for k in keys}
        tail[name]['parameters'] = model.parameter_counts()
    summary = dict(phase=phase, grids=results, last128=tail, fixed_step=1536,
                   weights='online', heldout_unique_images=512, query_gallery_episodes=1536, public_access=False)
    filename = 'b_summary.json' if phase == 'pilot_b' else 'c_summary.json'
    write(OUT/'pilot'/filename, summary)
    return summary


def select_b(summary):
    records = {}; passed = []
    mapping = [('ab_pixel_l2match', 'pixel_l2match'), ('ab_region_l2match', 'region_l2match'), ('ab_region_guided', 'region_guided')]
    for name, mode in mapping:
        g23, g20 = summary['grids']['23'], summary['grids']['20']
        r23, r20 = g23[name], g20[name]; a23, a20 = g23['a_ref'], g20['a_ref']
        checks = dict(r1_23_a=r23['r1'] >= a23['r1'], r1_20_a=r20['r1'] >= a20['r1'],
            r1_23_boq=r23['r1'] >= g23['boq']['r1'], r1_20_boq=r20['r1'] >= g20['boq']['r1'],
            boundary23=r23['boundary256_margin'] > a23['boundary256_margin'],
            worst23=r23['worst10_margin'] >= a23['worst10_margin']-.0001,
            safety23=r23['safety_vs_a']['rate'] <= .01, safety20=r20['safety_vs_a']['rate'] <= .01)
        score = (r23['boundary256_margin']-a23['boundary256_margin'])+.5*(r20['boundary256_margin']-a20['boundary256_margin'])+.5*(r23['worst10_margin']-a23['worst10_margin'])
        params = summary['last128'][name]['parameters']['total']
        record = dict(mode=mode, checks=checks, passed=all(checks.values()), score=score, parameters=params)
        records[name] = record
        if record['passed']: passed.append((name, record))
    order = {m: i for i, m in enumerate(B_MODES[2:])}
    passed.sort(key=lambda item: (-item[1]['score'], item[1]['parameters'], order[item[1]['mode']]))
    return dict(passed=bool(passed), selected_arm=passed[0][0] if passed else None,
        selected_b_mode=passed[0][1]['mode'] if passed else None, candidates=records,
        summary_sha256=sha(OUT/'pilot/b_summary.json'), contract_sha256=sha(OUT/'contract.json'))


def select_c(summary):
    b_summary = read(OUT/'pilot/b_summary.json'); selection = read(OUT/'b_selection.json')
    selected = selection['selected_arm']; candidates = summary['grids']
    g23, g20 = candidates['23']['abc_pilot'], candidates['20']['abc_pilot']
    b23, b20 = b_summary['grids']['23'], b_summary['grids']['20']
    checks = dict(cosine=g23['diagnostics']['abc_vs_own_ab_cosine_distance']['mean'] <= .030,
        r1_23_ab=g23['r1'] >= b23[selected]['r1'], r1_20_ab=g20['r1'] >= b20[selected]['r1'],
        r1_23_a=g23['r1'] >= b23['a_ref']['r1'], r1_20_a=g20['r1'] >= b20['a_ref']['r1'],
        boundary23=g23['boundary256_margin'] > b23[selected]['boundary256_margin'],
        safety23=g23['safety_vs_selected_ab']['rate'] <= .015)
    return dict(passed=all(checks.values()), checks=checks, selected_b_mode=selection['selected_b_mode'],
                summary_sha256=sha(OUT/'pilot/c_summary.json'), b_selection_sha256=sha(OUT/'b_selection.json'),
                contract_sha256=sha(OUT/'contract.json'))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--phase', choices=('smoke', 'pilot_b', 'pilot_c', 'formal'), required=True)
    parser.add_argument('--resume', action='store_true'); args = parser.parse_args(); os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True); phase = args.phase
    specification = registry()
    if (OUT/'contract.json').exists(): assert read(OUT/'contract.json') == specification
    else: write(OUT/'contract.json', specification)
    directory = OUT/({'smoke': 'smoke', 'pilot_b': 'pilot/b_controls', 'pilot_c': 'pilot/c_candidate', 'formal': 'formal'}[phase])
    directory.mkdir(parents=True, exist_ok=True)
    if phase != 'smoke':
        assert read(OUT/'smoke/engineering_acceptance.json')['passed']
        assert read(OUT/'history_after_smoke.json')['matches_before']
    if phase in ('pilot_c', 'formal'):
        selection = read(OUT/'b_selection.json'); assert selection['passed']
        assert selection['contract_sha256'] == sha(OUT/'contract.json')
        assert selection['summary_sha256'] == sha(OUT/'pilot/b_summary.json')
        assert read(OUT/'history_after_b_pilot.json')['matches_before']
    if phase == 'formal':
        cgate = read(OUT/'c_acceptance.json'); assert cgate['passed']
        assert cgate['contract_sha256'] == sha(OUT/'contract.json')
        assert cgate['b_selection_sha256'] == sha(OUT/'b_selection.json')
        assert cgate['summary_sha256'] == sha(OUT/'pilot/c_summary.json')
        assert read(OUT/'history_after_c_pilot.json')['matches_before']
    if phase == 'smoke': arms = SMOKE_ARMS
    elif phase == 'pilot_b': arms = B_ARMS
    elif phase == 'pilot_c': arms = dict(abc_pilot=('abc', selection['selected_b_mode'], 42))
    else:
        bmode = selection['selected_b_mode']
        arms = dict(a42=('a', 'none', 42), ab42=('ab', bmode, 42), abc42=('abc', bmode, 42),
                    abc43=('abc', bmode, 43), abc44=('abc', bmode, 44))
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU and torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0] >= 14000*1024**2, 'Insufficient GPU memory; no CPU training fallback'
    torch.cuda.set_per_process_memory_fraction(.86); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False); torch.use_deterministic_algorithms(True)
    with Path('/tmp/chapter3_'+GPU+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); check_metadata()
        for name in SOURCES:
            path = OUT/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists(): assert sha(path) == sha(ROOT/name)
            else: path.write_bytes((ROOT/name).read_bytes())
        visual = load_official('.cache/boq_official_v1', '/home/wt/.cache/torch/hub/facebookresearch_dinov2_main', 'cuda')
        frozen = tensor_hash(visual); banks, plan = open_cache(frozen)
        write(directory/'zero_start.json', zero_start(visual.aggregator, banks))
        models, averages = train(visual, banks, plan, phase, directory, arms, args.resume)
        assert tensor_hash(visual) == frozen; check_metadata()
        write(directory/'frozen_hash.json', dict(before=frozen, after=frozen, unchanged=True))
        if phase == 'smoke':
            smoke_baseline_control(visual.aggregator, banks, plan, models['a_ref'])
            write(directory/'engineering_acceptance.json', dict(passed=True, sources=specification['sources'],
                peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,
                checks=['zero start', 'step2 all active layers', 'pre-cap energy match1+-1e-5',
                        'KL/B retrieval gradient ratio<=.25', 'KL disconnected from A/C', 'STE=.15',
                        'A/C v2 exact initialization', 'region/guided exact initialization', 'frozen/history metadata']))
        elif phase == 'pilot_b':
            baseline_check(directory)
            summary = evaluate_gsv(visual, banks, models, directory, phase)
            write(OUT/'b_selection.json', select_b(summary))
        elif phase == 'pilot_c':
            summary = evaluate_gsv(visual, banks, models, directory, phase)
            write(OUT/'c_acceptance.json', select_c(summary))
        else:
            # Public datasets are imported only here, after both gate checks.
            from scripts.train_light_abc_vpr import public_evaluate
            public_evaluate(visual, {**models, **averages}, directory)
        assert tensor_hash(visual) == frozen; check_metadata()
        write(directory/'phase_complete.json', dict(phase=phase, official_hash=frozen, historical_metadata_unchanged=True))
        if phase != 'smoke':
            from scripts.report_light_abc_v3 import report
            report(OUT)
        print(f'PHASE {phase} COMPLETE', flush=True)


if __name__ == '__main__': main()
