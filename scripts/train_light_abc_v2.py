"""Preregistered GSV-only pilot followed by gated fresh formal training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
import argparse
from copy import deepcopy
import fcntl
import math
from pathlib import Path
import time
import json
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.official_boq import load_official
from src.models.light_abc_vpr import frozen_readout
from src.models.light_abc_v2 import LightABCV2, MODES
from scripts.train_light_abc_vpr import (Objective as OldObjective, read, write, tensor_hash,
    sha, open_cache, pack, lr_factor, save_checkpoint, SCHEDULE, CACHE, GPU)
from scripts.audit_light_abc_v2 import check_metadata

OUT = Path('logs/chapter3_light_abc_v2')
PILOT = {'a_v2': ('a', None, 42), 'ab_v2': ('ab', None, 42),
         'abc_c1': ('abc', 'c1_bounded', 42), 'abc_c2': ('abc', 'c2_scene_bias', 42),
         'abc_c12': ('abc', 'c12_bounded', 42)}
SOURCES = ('src/models/light_abc_v2.py', 'scripts/train_light_abc_v2.py',
           'scripts/run_light_abc_v2.py', 'scripts/report_light_abc_v2.py',
           'scripts/audit_light_abc_v2.py', 'scripts/check_light_abc_v2.py', 'src/models/light_abc_vpr.py',
           'scripts/train_light_abc_vpr.py', 'src/models/official_boq.py')


def registry():
    return dict(version=2, pilot_arms={k: list(v) for k, v in PILOT.items()}, steps=1536, smoke_steps=3,
        sources={p: sha(ROOT/p) for p in SOURCES}, cache_contract=sha(CACHE/'contract.json'),
        schedule_sha256=sha(SCHEDULE), init='same union C initialization then prune unused paths',
        official_width=384, max_parameters_exclusive=300000,
        settings=dict(patch_cap=.036, budget=.022, gate_anchor=.02, query_cap=.025, bias_cap=.25,
                      c_gradient_multiplier=.15, branch_nondegrade=.20, branch_anchor=.03,
                      slack=.004, protect_slack=.003, protect_anchor=.05,
                      ab_weight=.5, abc_weight=.5, protect_weight=.30,
                      learning_rates=[3e-4, 6e-4, 5e-4], weight_decay=.001, global_clip=1.,
                      warmup_steps=77, final_lr_fraction=.2, ema=.995, bias_corrected=True),
        gsv_protocol=dict(gallery='view0 all4224 places', queries='views1/2/3 last128 places, n384',
                          margin='own-place positive minus largest different-place GPS>=50m negative',
                          retrieval='unfiltered full gallery single inner product',
                          boundary='lowest64 frozenBoQ margins separately pergrid, stable ascending',
                          worst10='ceil(384*.10)=39 lowest candidate margins',
                          safety='frozenBoQ positive margin, decrease >.01', pilot_weights='online fixed1536 only'),
        gates=dict(cosine_distance23_max=.030, r1_23_ge_boq=True, r1_20_ge_boq=True,
                   r1_23_ge_ab=True, boundary23_gt_ab=True, boundary23_gt_boq=True,
                   safety_degradation23_max=.05),
        selection=dict(score='boundary_margin23 + .5*boundary_margin20',
                       tie='fewer actual trainable parameters, then c2_scene_bias, c1_bounded, c12_bounded',
                       no_candidate='stop before formal or public imports'),
        public_policy='Only after pilot passed and all five formal arms reached1536; both online andEMA, no public selection',
        causal_scope='C variants change only enabled C paths under same v2 objective; v1->v2 changes several factors, not a four-factor causal attribution')


class ObjectiveV2(OldObjective):
    @staticmethod
    def anchor(z, reference):
        return (1-(z*reference.detach()).sum(-1)).mean()

    def nondegrade(self, z, reference, positive, negative, slack=.004):
        target = self.margin(reference.detach(), positive, negative)
        current = self.margin(z, positive, negative)
        valid = positive.any(1) & negative.any(1) & (target > 0)
        return F.relu(target-slack-current)[valid].mean() if valid.any() else z.sum()*0

    def branch(self, z, reference, labels, positive, negative):
        ap, p, an, n = self.miner(z, labels); valid_neg = negative[an, n]
        metric = self.ms(z, labels, (ap, p, an[valid_neg], n[valid_neg]))
        sims = z@z.T
        worst = sims.masked_fill(~positive, torch.inf).min(1).values
        rival = sims.masked_fill(~negative, -torch.inf).max(1).values
        valid = positive.any(1) & negative.any(1)
        hard = F.softplus((rival-worst)[valid]/.04).mean() if valid.any() else z.sum()*0
        return metric+.15*hard+.20*self.nondegrade(z, reference, positive, negative)+.03*self.anchor(z, reference)

    def __call__(self, output, reference, labels, positive, negative, spatial):
        ab = self.branch(output['z_ab'], reference, labels, positive, negative)
        gate_loss = .02*(output['gate'].mean((1, 2, 3))-.5).square().mean() if spatial else ab.new_zeros(())
        if output['z_abc'] is None:
            return ab+gate_loss, dict(ab=float(ab.detach()), gate_loss=float(gate_loss.detach()))
        abc = self.branch(output['z_abc'], reference, labels, positive, negative)
        protect = self.nondegrade(output['z_abc'], output['z_ab'].detach(), positive, negative, slack=.003)
        protect = protect+.05*self.anchor(output['z_abc'], output['z_ab'].detach())
        return .5*ab+.5*abc+.30*protect+gate_loss, dict(ab=float(ab.detach()), abc=float(abc.detach()),
                    protect=float(protect.detach()), gate_loss=float(gate_loss.detach()))


def create_arm(agg, kind, mode, seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = LightABCV2(agg, kind, mode or 'c12_bounded').cuda().train()
    assert model.parameter_counts()['total'] < 300000
    groups = []
    for module, rate in ((model.a, 3e-4), (model.b, 6e-4), (model.c, 5e-4)):
        params = list(module.parameters()) if module is not None else []
        if params: groups.append(dict(params=params, lr=rate, initial_lr=rate))
    return model, torch.optim.AdamW(groups, weight_decay=.001)


@torch.no_grad()
def safety(output, last, spatial):
    delta = output['delta']; norm = last.norm(dim=1).clamp_min(1e-12)
    patch = delta.norm(dim=1)/norm
    image = delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1).clamp_min(1e-12)
    assert torch.isfinite(delta).all() and torch.isfinite(output['gate']).all()
    assert patch.max() <= (.036 if spatial else .018)+2e-7
    assert image.max() <= .022+2e-7
    assert (output['gate'] >= 0).all() and (output['gate'] <= 1).all()
    query_max = float(output['query_relative_shift'].max()) if output['z_abc'] is not None else 0.
    assert query_max <= .025+3e-7
    if output['z_abc'] is not None: assert float(output['attention_bias_max']) <= .25+1e-7
    return dict(patch_ratio_max=float(patch.max()), image_ratio_max=float(image.max()),
        patch_ratio_spatial_std=float(patch.flatten(1).std(1, unbiased=False).mean()),
        image_scale_mean=float(output['image_scale'].mean()), gate_mean=float(output['gate'].mean()),
        gate_std=float(output['gate'].std()), query_relative_shift_max=query_max)


def gradients(model, step):
    groups = {}
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f'No gradient in {name}'
        assert torch.isfinite(parameter.grad).all(), f'Nonfinite gradient in {name}'
        key = name.rsplit('.', 1)[0] if name.endswith(('.weight', '.bias')) else name
        groups[key] = groups.get(key, 0.)+float(parameter.grad.norm())
    required = ['a.up'] if step == 1 else list(groups)
    if step == 1 and model.c is not None:
        if model.c.use_c1: required += ['c.q_adapt_up.0', 'c.q_adapt_up.1']
        if model.c.use_c2: required += ['c.scale']
    for name in required: assert groups[name] > 0, (step, name, groups[name])
    return groups


@torch.no_grad()
def zero_start(agg, banks):
    result = {}; originals = {}
    for name, (kind, mode, seed) in PILOT.items():
        model, _ = create_arm(agg, kind, mode, seed)
        state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        originals[name] = state
        record = dict(parameters=model.parameter_counts())
        for grid in (20, 23):
            maps = tuple(torch.from_numpy(np.array(x[16384:16386], copy=True)).cuda().float() for x in banks[grid][0])
            ref = frozen_readout(agg, maps[1]); out = model(maps, agg, return_aux=True)
            safety(out, maps[1], model.b.spatial)
            assert out['delta'].count_nonzero() == 0
            errors = {}
            for key in ('z_ab', 'z_abc'):
                z = out[key]
                if z is None: continue
                errors[key] = float((z-ref).abs().max()); assert errors[key] < 1e-6
                assert z.shape == (2, 12288)
                torch.testing.assert_close(z.norm(dim=-1), torch.ones(2, device='cuda'), atol=1e-6, rtol=0)
            record[str(grid)] = errors
        result[name] = record
        del model
    # Exact common initialization is essential for the intended C-path contrasts.
    for name, state in originals.items():
        for key, value in state.items():
            if key.startswith('a.'): assert torch.equal(value, originals['a_v2'][key])
            if key.startswith('b.'): assert torch.equal(value, originals['ab_v2'][key])
            if key.startswith('c.'): assert torch.equal(value, originals['abc_c12'][key])
    result['common_initialization_equal'] = True
    torch.cuda.empty_cache()
    return result


def train(visual, banks, plan, phase, directory, arms, resume):
    pairs = {k: create_arm(visual.aggregator, *v) for k, v in arms.items()}
    models = {k: v[0] for k, v in pairs.items()}; opts = {k: v[1] for k, v in pairs.items()}
    emas = {k: {n: torch.zeros_like(p) for n, p in m.state_dict().items()} for k, m in models.items()}
    start = 0; path = directory/'training.pt'
    if resume and path.exists():
        assert phase != 'smoke', 'Smoke must run all health checks from zero, never resume its updates'
        state = torch.load(path, map_location='cuda', weights_only=True); start = state['step']
        assert set(state['weights']) == set(arms)
        for name, model in models.items():
            model.load_state_dict(state['weights'][name]); opts[name].load_state_dict(state['optimizers'][name])
        emas = state['ema_accumulators']; torch.set_rng_state(state['rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        log_path = directory/'train.jsonl'
        if log_path.exists():
            lines = log_path.read_text().splitlines()
            kept = [line for line in lines if json.loads(line)['step'] <= start]
            discarded = [line for line in lines if json.loads(line)['step'] > start]
            if discarded:
                (directory/f'recovery_uncheckpointed_{time.time_ns()}.jsonl').write_text('\n'.join(discarded)+'\n')
                log_path.write_text('\n'.join(kept)+'\n')
    elif path.exists(): raise FileExistsError('Use --resume, never overwrite existing weights')
    objective = ObjectiveV2(); health = {}; total = 3 if phase == 'smoke' else 1536
    started = time.time()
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
                stats = safety(out, maps[1], model.b.spatial)
                loss, pieces = objective(out, reference, labels, pos, neg, model.b.spatial)
                assert torch.isfinite(loss)
                if phase == 'smoke' and step == 2 and model.c is not None:
                    # Check STE Jacobian exactly, before any parameter update.
                    probe = objective.branch(out['z_abc'], reference, labels, pos, neg)
                    source_grad, scaled_grad = torch.autograd.grad(probe, (out['enhanced'], out['enhanced_for_c']), retain_graph=True)
                    torch.testing.assert_close(source_grad, .15*scaled_grad, atol=1e-10, rtol=1e-5)
                    to_ab = torch.autograd.grad(probe, (model.a.up.weight, model.b.gate_out.weight), retain_graph=True)
                    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in to_ab)
                    health[name+'_STE'] = dict(scale=.15, source_norm=float(source_grad.norm()),
                          scaled_input_norm=float(scaled_grad.norm()), A_B_norms=[float(g.norm()) for g in to_ab])
                loss.backward()
                if phase == 'smoke': health[f'{name}_step{step}'] = gradients(model, step)
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for key, value in model.state_dict().items(): emas[name][key].mul_(.995).add_(value, alpha=.005)
                entry['arms'][name] = dict(loss=float(loss.detach()), grad_norm=float(grad), **pieces, **stats)
                del out, loss
            torch.cuda.synchronize(); entry['seconds'] = time.time()-tick
            entry['peak_gpu_mib'] = torch.cuda.max_memory_allocated()/1024**2
            log.write(json.dumps(entry, allow_nan=False)+'\n')
            if step <= 3 or step % 16 == 0:
                print(json.dumps(dict(phase=phase, step=step, elapsed=round(time.time()-started, 1),
                   seconds=round(entry['seconds'], 2), losses={k: round(v['loss'], 5) for k, v in entry['arms'].items()}, peak_mib=round(entry['peak_gpu_mib']))), flush=True)
            if step % 32 == 0 or step == total: save_checkpoint(path, models, opts, emas, step)
            del maps, labels, reference, pos, neg
    if phase == 'smoke':
        write(directory/'gradient_health.json', health); return models, {}
    averages = {}
    for name, model in models.items():
        model.eval(); ema = deepcopy(model).eval()
        ema.load_state_dict({k: v/(1-.995**1536) for k, v in emas[name].items()})
        averages[name+'_ema'] = ema
        final = directory/(name+'_final.pt')
        if not final.exists():
            torch.save(dict(step=1536, online={k: v.cpu() for k, v in model.state_dict().items()},
                            ema={k: v.cpu() for k, v in ema.state_dict().items()}, spec=arms[name]), final)
    write(directory/'training_complete.json', dict(step=1536, arms=list(arms)))
    return models, averages


def haversine(left, right):
    left, right = np.deg2rad(left), np.deg2rad(right)
    value = np.sin((left[:, None, 0]-right[None, :, 0])/2)**2
    value += np.cos(left[:, None, 0])*np.cos(right[None, :, 0])*np.sin((left[:, None, 1]-right[None, :, 1])/2)**2
    return 12742000*np.arcsin(np.sqrt(np.clip(value, 0, 1)))


@torch.inference_mode()
def gallery_metrics(gallery, queries, gps, query_ids):
    gallery = torch.from_numpy(gallery).cuda(); queries = torch.from_numpy(queries).cuda()
    score = queries@gallery.T
    labels = query_ids//4; truth = torch.as_tensor(labels, device='cuda')
    distances = haversine(gps[query_ids], gps[::4])
    negative = torch.from_numpy((distances >= 50) & (labels[:, None] != np.arange(4224)[None])).cuda()
    margin = score[torch.arange(len(query_ids), device='cuda'), truth]-score.masked_fill(~negative, -torch.inf).max(1).values
    assert torch.isfinite(margin).all()
    top = score.topk(20, dim=1).indices
    hits = torch.stack([(top[:, :k] == truth[:, None]).any(1) for k in (1, 5, 10, 20)], dim=1)
    return margin.cpu().numpy(), hits.cpu().numpy(), top.cpu().numpy()


@torch.inference_mode()
def pilot_evaluate(visual, banks, models, directory):
    # No public imports, file reads or descriptors in this entire pilot function.
    results = {}; query_ids = (np.arange(4096, 4224)[:, None]*4+np.arange(1, 4)[None]).reshape(-1)
    rows = np.concatenate((np.arange(0, 16896, 4), query_ids)); query_lookup = {int(q): i for i, q in enumerate(query_ids)}
    trace = [json.loads(x) for x in (directory/'train.jsonl').read_text().splitlines()][-128:]
    for grid in (23, 20):
        gallery = {k: np.empty((4224, 12288), np.float32) for k in ('boq', *models)}
        query = {k: np.empty((384, 12288), np.float32) for k in ('boq', *models)}
        diagnostics = {k: {} for k in models}
        def collect(name, key, tensor):
            diagnostics[name].setdefault(key, []).append(tensor.detach().float().reshape(-1).cpu().numpy())
        for begin in range(0, len(rows), 16):
            ids = rows[begin:begin+16]
            maps = tuple(torch.from_numpy(np.array(x[ids], copy=True)).cuda().float() for x in banks[grid][0])
            outputs = {'boq': frozen_readout(visual.aggregator, maps[1])}
            is_gallery = begin < 4224
            for name, model in models.items():
                out = model(maps, visual.aggregator, return_aux=True)
                outputs[name] = out['z_abc'] if out['z_abc'] is not None else out['z_ab']
                if not is_gallery:
                    ratio = out['delta'].norm(dim=1)/maps[1].norm(dim=1).clamp_min(1e-12)
                    collect(name, 'patch_ratio_spatial_std', ratio.flatten(1).std(1, unbiased=False))
                    collect(name, 'image_scale', out['image_scale'])
                    collect(name, 'gate_mean', out['gate'].flatten(1).mean(1))
                    if out['z_abc'] is not None:
                        collect(name, 'abc_vs_own_ab_cosine_distance', (1-F.cosine_similarity(out['z_abc'], out['z_ab'])).clamp_min(0))
                        collect(name, 'query_relative_shift', out['query_relative_shift'])
                    # Operator-only counterfactual holds raw/gate/caps fixed:
                    # move g before the patch bound, without retraining a model.
                    norm = maps[1].norm(dim=1, keepdim=True)
                    proposed = .25*norm*(768**-.5)*out['raw']*out['gate']
                    rp = proposed.norm(dim=1, keepdim=True)/(.036*norm).clamp_min(1e-12)
                    before = proposed*(1+rp.pow(4)).pow(-.25)
                    ri = before.flatten(1).norm(dim=1)/(.022*maps[1].flatten(1).norm(dim=1)).clamp_min(1e-12)
                    before = before*(1+ri.pow(4)).pow(-.25)[:, None, None, None]
                    collect(name, 'counterfactual_gate_before_bound_patch_std', (before.norm(dim=1)/norm[:, 0].clamp_min(1e-12)).flatten(1).std(1, unbiased=False))
                del out
            for name, values in outputs.items():
                if is_gallery: gallery[name][ids//4] = values.cpu().numpy()
                else: query[name][[query_lookup[int(q)] for q in ids]] = values.cpu().numpy()
            if begin % (16*80) == 0: print(f'GSV grid{grid} encoding {begin}/{len(rows)}', flush=True)
        margins = {}; hits = {}; top = {}; arrays = dict(query_ids=query_ids, gallery_ids=np.arange(0, 16896, 4))
        for name in gallery:
            margins[name], hits[name], top[name] = gallery_metrics(gallery[name], query[name], banks[grid][1], query_ids)
            arrays[name+'_margin'] = margins[name]; arrays[name+'_hits'] = hits[name]; arrays[name+'_top20'] = top[name]
        boundary = np.argsort(margins['boq'], kind='stable')[:64]; safe = margins['boq'] > 0
        arrays['boundary_query_indices'] = boundary
        metrics = {}
        for name in gallery:
            margin = margins[name]
            metrics[name] = dict(r1=int(hits[name][:, 0].sum()), counts=hits[name].sum(0).tolist(),
                recall=(hits[name].mean(0)*100).tolist(), mean_margin=float(margin.mean()),
                boundary64_margin=float(margin[boundary].mean()), worst10_margin=float(np.sort(margin)[:39].mean()),
                safe_count=int(safe.sum()), safety_degradation_rate=float(((margins['boq']-margin)[safe] > .01).mean()),
                safety_degraded_count=int(((margins['boq']-margin)[safe] > .01).sum()))
            if name in diagnostics:
                for key, values in diagnostics[name].items():
                    x = np.concatenate(values)
                    metrics[name][key] = dict(mean=float(x.mean()), maximum=float(x.max()), p95=float(np.quantile(x, .95)))
        results[str(grid)] = metrics
        np.savez_compressed(directory/f'gsv_grid{grid}.npz', **arrays)
        write(directory/f'gsv_grid{grid}.json', metrics)
        del gallery, query
    tail = {}
    for name in models:
        tail[name] = dict(ab_loss=float(np.mean([x['arms'][name]['ab'] for x in trace])),
            protect_activation=float(np.mean([x['arms'][name].get('protect', 0) > 0 for x in trace])),
            protect_mean=float(np.mean([x['arms'][name].get('protect', 0) for x in trace])),
            parameters=models[name].parameter_counts())
        tail[name]['ab_loss_minus_independent_ab'] = tail[name]['ab_loss']-float(np.mean([x['arms']['ab_v2']['ab'] for x in trace]))
    summary = dict(grids=results, last128=tail, fixed_step=1536, pilot_weights='online', public_access=False)
    write(OUT/'pilot_summary.json', summary); write(directory/'pilot_summary.json', summary)
    return summary


def select(summary):
    grids = summary['grids']; good = []; candidates = {}
    for name, mode in [('abc_c1', 'c1_bounded'), ('abc_c2', 'c2_scene_bias'), ('abc_c12', 'c12_bounded')]:
        g23, g20 = grids['23'][name], grids['20'][name]
        checks = dict(cosine=g23['abc_vs_own_ab_cosine_distance']['mean'] <= .030,
            r1_23_boq=g23['r1'] >= grids['23']['boq']['r1'], r1_20_boq=g20['r1'] >= grids['20']['boq']['r1'],
            r1_23_ab=g23['r1'] >= grids['23']['ab_v2']['r1'],
            boundary_23_ab=g23['boundary64_margin'] > grids['23']['ab_v2']['boundary64_margin'],
            boundary_23_boq=g23['boundary64_margin'] > grids['23']['boq']['boundary64_margin'],
            safety=g23['safety_degradation_rate'] <= .05)
        score = g23['boundary64_margin']+.5*g20['boundary64_margin']
        parameters = summary['last128'][name]['parameters']['total']
        candidates[name] = dict(mode=mode, checks=checks, passed=all(checks.values()), score=score, parameters=parameters)
        if all(checks.values()): good.append((name, candidates[name]))
    priority = {'c2_scene_bias': 0, 'c1_bounded': 1, 'c12_bounded': 2}
    good.sort(key=lambda x: (-x[1]['score'], x[1]['parameters'], priority[x[1]['mode']]))
    selected = good[0][1]['mode'] if good else None
    return dict(passed=bool(good), selected_c_mode=selected, candidates=candidates,
                pilot_summary_sha256=sha(OUT/'pilot_summary.json'), contract_sha256=sha(OUT/'contract.json'))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--phase', choices=('smoke', 'pilot', 'formal'), required=True)
    parser.add_argument('--resume', action='store_true'); args = parser.parse_args(); os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    specification = registry()
    if (OUT/'contract.json').exists(): assert read(OUT/'contract.json') == specification
    else: write(OUT/'contract.json', specification)
    phase = args.phase; directory = OUT/phase; directory.mkdir(exist_ok=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU and torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0] >= 14000*1024**2, 'Insufficient GPU memory; no CPU fallback'
    torch.cuda.set_per_process_memory_fraction(.86); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False); torch.use_deterministic_algorithms(True)
    if phase in ('pilot', 'formal'):
        assert read(OUT/'smoke'/'engineering_acceptance.json')['passed']
        assert read(OUT/'history_after_smoke.json')['matches_before']
    if phase == 'formal':
        gate = read(OUT/'selection.json')
        assert gate['passed'] and gate['selected_c_mode'] in MODES
        assert gate['pilot_summary_sha256'] == sha(OUT/'pilot_summary.json')
        assert gate['contract_sha256'] == sha(OUT/'contract.json')
        assert read(OUT/'history_after_pilot.json')['matches_before']
        mode = gate['selected_c_mode']
        arms = dict(a42=('a', None, 42), ab42=('ab', None, 42), abc42=('abc', mode, 42),
                    abc43=('abc', mode, 43), abc44=('abc', mode, 44))
    else: arms = PILOT
    with Path('/tmp/chapter3_'+GPU+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); check_metadata()
        for name in SOURCES:
            path = OUT/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists(): assert sha(path) == sha(ROOT/name)
            else: path.write_bytes((ROOT/name).read_bytes())
        visual = load_official('.cache/boq_official_v1', '/home/wt/.cache/torch/hub/facebookresearch_dinov2_main', 'cuda')
        frozen = tensor_hash(visual); banks, plan = open_cache(frozen)
        zero = zero_start(visual.aggregator, banks); write(directory/'zero_start.json', zero)
        models, averages = train(visual, banks, plan, phase, directory, arms, args.resume)
        assert tensor_hash(visual) == frozen; check_metadata()
        write(directory/'frozen_hash.json', dict(before=frozen, after=frozen, unchanged=True))
        if phase == 'smoke':
            write(directory/'engineering_acceptance.json', dict(passed=True, sources=specification['sources'],
                peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,
                tests=['zero descriptors/delta, both grids', 'all active layers bootstrapped step2',
                       'STE Jacobian=.15 and C->AB nonzero', 'patch/image/query/bias bounds', 'frozen hash and history metadata']))
            print('ENGINEERING SMOKE PASSED', flush=True)
        elif phase == 'pilot':
            summary = pilot_evaluate(visual, banks, models, directory)
            decision = select(summary); write(OUT/'selection.json', decision)
            print(json.dumps(decision), flush=True)
            from scripts.report_light_abc_v2 import report
            report(OUT)
        else:
            # The only import/call site of public dataset evaluation is here.
            from scripts.train_light_abc_vpr import public_evaluate
            public_evaluate(visual, {**models, **averages}, directory)
            from scripts.report_light_abc_v2 import report
            report(OUT)
        assert tensor_hash(visual) == frozen; check_metadata()
        write(directory/'phase_complete.json', dict(phase=phase, official_hash=frozen, historical_metadata_unchanged=True))


if __name__ == '__main__': main()
