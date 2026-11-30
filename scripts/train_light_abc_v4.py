"""Exact B-space/image-budget factorial controls and preregistered gates."""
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
from src.models.light_abc_v4 import LightABCV4, B_MODES, SPATIAL_MODES
from scripts.train_light_abc_v2 import ObjectiveV2, gradients
from scripts.train_light_abc_v3 import ObjectiveV3 as ObjectiveV4, all_galleries, summaries, raw_from_npz
from scripts.train_light_abc_vpr import read, write, tensor_hash, sha, open_cache, pack, lr_factor, save_checkpoint, CACHE, SCHEDULE, GPU
from scripts.audit_light_abc_v4 import check_metadata

OUT = Path('logs/chapter3_light_abc_v4')
B_ARMS = {'a_ref': ('a','none',42), 'ab_pixel_exact': ('ab','pixel_exact',42),
          'ab_region_exact': ('ab','region_exact',42), 'ab_budget_only': ('ab','budget_only',42),
          'ab_region_budget': ('ab','region_budget',42)}
SMOKE_ARMS = dict(B_ARMS, abc_pixel=('abc','pixel_exact',42), abc_region=('abc','region_exact',42),
                 abc_region_budget=('abc','region_budget',42))
SOURCES = ('src/models/light_abc_v4.py','scripts/train_light_abc_v4.py','scripts/run_light_abc_v4.py',
           'scripts/report_light_abc_v4.py','scripts/check_light_abc_v4.py','scripts/check_light_abc_v4_galleries.py','scripts/audit_light_abc_v4.py',
           'src/models/light_abc_vpr.py','src/models/light_abc_v2.py','src/models/light_abc_v3.py',
           'src/models/official_boq.py','scripts/train_light_abc_vpr.py','scripts/train_light_abc_v2.py',
           'scripts/train_light_abc_v3.py')


def registry():
    return dict(version=4, sources={n: sha(ROOT/n) for n in SOURCES}, steps=1536, smoke_steps=3,
        b_arms={n: list(v) for n, v in B_ARMS.items()}, cache_contract=sha(CACHE/'contract.json'),
        schedule_sha256=sha(SCHEDULE),
        fixed=dict(A='unchanged MLGA', C='unchanged ICQCv2/c12_bounded',
                   objective='v2 main retrieval without gate_loss; identical v3 main loss; no KL',
                   rates=[3e-4,6e-4,5e-4], weight_decay=.001, global_clip=1., warmup_steps=77,
                   final_lr_fraction=.2, ema=.995, bias_corrected=True, C_to_AB_STE=.15),
        b=dict(base_patch_cap=.036, base_multiplier=.5, modulation_a=.14,
               match_epsilon=1e-12, extra_local_radial_bound=False, image_budget=.022,
               image_head_parameters=97, image_scale_range=[.78,1.22],
               spatial_init='same as v3; separate seed+31003 RNG fork',
               budget_init='separate seed+41003 RNG fork, last weight Normal(0,.01) and bias0',
               pure_spatial_analytic_patch_bound=.018*1.14/.86,
               joint_analytic_patch_bound=1.22*.018*1.14/.86,
               final_energy_tolerance=1e-6,
               counterfactual='same raw and same actual s_img; not two independently trained heads'),
        baseline=dict(references=['logs/chapter3_light_abc_v2/pilot/a_v2_final.pt',
                                  'logs/chapter3_light_abc_v3/pilot/b_controls/a_ref_final.pt'],
                      online_and_ema='exact tensor equality, maximum error0'),
        gsv=dict(galleries='views0..3,4224 places each', queries='1536 episodes,512 distinct images,last128 places',
                 margin='sameplace positive minus max differentplace GPS>=50m negative',
                 boundary='fixed256 lowest frozenBoQ margin indices pergrid',
                 worst10='fixed154 lowest frozenBoQ margin indices; own-tail diagnostic separately',
                 compatible_subtable='galleryview0,384 queries', pilot_weights='online fixed1536 only'),
        b_gate=dict(candidates=['pixel_exact','region_exact','region_budget'],
            pure=dict(r1_23_ge_a_and_boq=True,r1_20_ge_a=True,gview0_r1_20_ge_boq=True,
                      boundary23_gt_a=True,boundary20_drop_max=.00002,worst23_drop_max=.00005,
                      safety_drop=.008,safety_both_max=.01),
            joint_extra=dict(r1_both_ge_budget=True,boundary23_gt_budget=True,
                             worst23_budget_drop_max=.00005,safety_budget_both_max=.01),
            score='(boundary23-A23)+.5*(boundary20-A20)+.5*(worst23-Aworst23)',
            tie='fewer parameters then pixel_exact,region_exact,region_budget', budget_only_not_candidate=True),
        c_gate=dict(cosine23_max=.030,r1_both_ge_selected_ab=True,r1_23_ge_boq=True,
                    boundary23_gt_selected_ab=True,safety_drop=.008,safety_both_max=.015),
        factorial=dict(cells={'00':'a_ref','01':'ab_region_exact','10':'ab_budget_only','11':'ab_region_budget'},
                       interaction='Y11-Y10-Y01+Y00', pixel_extra_control=True),
        gradient_health='finite all grads, nonzero per active layer; centered score output bias is a null direction',
        zero_energy_ratio='both vectors zero -> report1; all actual nonzero inputs asserted <1e-6',
        public_policy='No public access before both gates and all five fresh formal models complete1536')


def create_arm(agg, kind, mode, seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = LightABCV4(agg, kind, mode, seed).cuda().train()
    assert model.parameter_counts()['total'] < 300000
    groups=[]
    for module, rate in ((model.a,3e-4),(model.b,6e-4),(model.c,5e-4)):
        parameters=list(module.parameters()) if module is not None else []
        if parameters: groups.append(dict(params=parameters,lr=rate,initial_lr=rate))
    return model, torch.optim.AdamW(groups,weight_decay=.001)


@torch.no_grad()
def safety(out, last, mode):
    patch=out['delta'].norm(dim=1)/last.norm(dim=1).clamp_min(1e-12)
    image=out['delta'].flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1).clamp_min(1e-12)
    upper={'none':.018,'budget_only':.02196,'pixel_exact':.018*1.14/.86,
           'region_exact':.018*1.14/.86,'region_budget':1.22*.018*1.14/.86}[mode]
    assert torch.isfinite(out['delta']).all() and patch.max() <= upper+2e-7 and image.max() <= .022+2e-7
    if mode in ('pixel_exact','region_exact','budget_only'): assert patch.max() < .024
    if mode == 'region_budget': assert patch.max() < .030
    pre_error=(out['energy_match_ratio']-1).abs()
    final_error=(out['final_counterfactual_ratio']-1).abs()
    assert pre_error.max() < 1e-6 and final_error.max() < 1e-6, (float(pre_error.max()),float(final_error.max()))
    m=out['gate']; s=out['s_img']
    assert m.min() >= .86-1e-7 and m.max() <= 1.14+1e-7
    assert s.min() >= .78-1e-7 and s.max() <= 1.22+1e-7
    if mode not in SPATIAL_MODES: assert (m == 1).all()
    if mode not in ('budget_only','region_budget'): assert (s == 1).all()
    qmax=float(out['query_relative_shift'].max()) if out['z_abc'] is not None else 0.
    assert qmax <= .025+3e-7
    return dict(patch_ratio_max=float(patch.max()),image_ratio_max=float(image.max()),image_ratio_mean=float(image.mean()),
        energy_match_ratio_mean=float(out['energy_match_ratio'].mean()),energy_match_max_error=float(pre_error.max()),
        final_counterfactual_ratio_mean=float(out['final_counterfactual_ratio'].mean()),final_counterfactual_max_error=float(final_error.max()),
        final_energy_ratio_mean=float(out['final_energy_ratio'].mean()),
        post_local_energy_ratio_mean=float(out['post_local_energy_ratio'].mean()),
        patch_ratio_spatial_std=float(patch.flatten(1).std(1,unbiased=False).mean()),
        m_rms_mean=float(m.flatten(1).square().mean(1).sqrt().mean()),m_mean=float(m.mean()),
        m_spatial_std=float(m.flatten(1).std(1,unbiased=False).mean()),
        s_img_mean=float(s.mean()),s_img_min=float(s.min()),s_img_max=float(s.max()),s_img_std=float(s.std(unbiased=False)),
        image_scale_mean=float(out['image_scale'].mean()),query_relative_shift_max=qmax)


@torch.no_grad()
def zero_start(agg,banks):
    results={};states={}
    for name,spec in SMOKE_ARMS.items():
        model,_=create_arm(agg,*spec)
        states[name]={k:v.cpu().clone() for k,v in model.state_dict().items()}
        record=dict(parameters=model.parameter_counts())
        for grid in (20,23):
            maps=tuple(torch.from_numpy(np.array(x[16384:16386],copy=True)).cuda().float() for x in banks[grid][0])
            ref=frozen_readout(agg,maps[1]);out=model(maps,agg,return_aux=True)
            safety(out,maps[1],model.b_mode);assert out['delta'].count_nonzero() == 0
            error={}
            for key in ('z_ab','z_abc'):
                z=out[key]
                if z is None:continue
                assert z.shape == (2,12288)
                torch.testing.assert_close(z.norm(dim=-1),torch.ones(2,device='cuda'),atol=1e-6,rtol=0)
                error[key]=float((z-ref).abs().max());assert error[key] < 1e-6
            record[str(grid)]=error
        results[name]=record
    torch.manual_seed(42);original_a=LightABCV2(agg,'a').state_dict()
    torch.manual_seed(42);original_c=LightABCV2(agg,'abc','c12_bounded').state_dict()
    assert all(torch.equal(v.cpu(),states['a_ref'][k]) for k,v in original_a.items())
    for state in states.values():
        assert all(torch.equal(v,states['a_ref'][k]) for k,v in state.items() if k.startswith('a.'))
        assert all(torch.equal(v,original_c[k].cpu()) for k,v in state.items() if k.startswith('c.'))
    for name,prefix in [('ab_region_exact','b.spatial_score.'),('ab_budget_only','b.img_head.')]:
        assert all(torch.equal(v,states['ab_region_budget'][k]) for k,v in states[name].items() if k.startswith(prefix))
    results['initial_A_C_v2_exact']=True;results['factorial_common_heads_exact']=True
    torch.cuda.empty_cache();return results


def baseline_check(directory):
    new=torch.load(directory/'a_ref_final.pt',map_location='cpu',weights_only=True);results={}
    for label,path in [('v2',ROOT/'logs/chapter3_light_abc_v2/pilot/a_v2_final.pt'),
                       ('v3',ROOT/'logs/chapter3_light_abc_v3/pilot/b_controls/a_ref_final.pt')]:
        old=torch.load(path,map_location='cpu',weights_only=True);results[label]={}
        for branch in ('online','ema'):
            exact=old[branch].keys()==new[branch].keys() and all(torch.equal(old[branch][k],new[branch][k]) for k in old[branch])
            maximum=max(float((old[branch][k]-new[branch][k]).abs().max()) for k in old[branch])
            results[label][branch]=dict(exact_tensor_equal=exact,max_abs=maximum)
    results['passed']=all(row['exact_tensor_equal'] for item in results.values() for row in item.values())
    write(OUT/'baseline_reproduction.json',results);assert results['passed'],'A-reference drift'


def select_b(summary):
    grids=summary['grids'];records={};passed=[]
    for name,mode in [('ab_pixel_exact','pixel_exact'),('ab_region_exact','region_exact'),('ab_region_budget','region_budget')]:
        g23,g20=grids['23'],grids['20'];r23,r20=g23[name],g20[name];a23,a20=g23['a_ref'],g20['a_ref']
        checks=dict(r1_23_a=r23['r1']>=a23['r1'],r1_23_boq=r23['r1']>=g23['boq']['r1'],
            r1_20_a=r20['r1']>=a20['r1'],gview0_r1_20_boq=r20['gview0']['r1']>=g20['boq']['gview0']['r1'],
            boundary23_a=r23['boundary256_margin']>a23['boundary256_margin'],
            boundary20_a=r20['boundary256_margin']>=a20['boundary256_margin']-.00002,
            worst23_a=r23['worst10_margin']>=a23['worst10_margin']-.00005,
            safety23_a=r23['safety_vs_a']['rate']<=.01,safety20_a=r20['safety_vs_a']['rate']<=.01)
        if mode=='region_budget':
            b23,b20=g23['ab_budget_only'],g20['ab_budget_only']
            checks.update(r1_23_budget=r23['r1']>=b23['r1'],r1_20_budget=r20['r1']>=b20['r1'],
                boundary23_budget=r23['boundary256_margin']>b23['boundary256_margin'],
                worst23_budget=r23['worst10_margin']>=b23['worst10_margin']-.00005,
                safety23_budget=r23['safety_vs_budget']['rate']<=.01,safety20_budget=r20['safety_vs_budget']['rate']<=.01)
        score=(r23['boundary256_margin']-a23['boundary256_margin'])+.5*(r20['boundary256_margin']-a20['boundary256_margin'])+.5*(r23['worst10_margin']-a23['worst10_margin'])
        record=dict(mode=mode,checks=checks,passed=all(checks.values()),score=score,parameters=summary['last128'][name]['parameters']['total'])
        records[name]=record
        if record['passed']:passed.append((name,record))
    order={m:i for i,m in enumerate(SPATIAL_MODES)}
    passed.sort(key=lambda item:(-item[1]['score'],item[1]['parameters'],order[item[1]['mode']]))
    return dict(passed=bool(passed),selected_arm=passed[0][0] if passed else None,
        selected_b_mode=passed[0][1]['mode'] if passed else None,candidates=records,
        summary_sha256=sha(OUT/'pilot/b_summary.json'),contract_sha256=sha(OUT/'contract.json'))


def select_c(summary):
    b=read(OUT/'pilot/b_summary.json');selection=read(OUT/'b_selection.json');selected=selection['selected_arm']
    g23,g20=summary['grids']['23']['abc_pilot'],summary['grids']['20']['abc_pilot']
    b23,b20=b['grids']['23'],b['grids']['20']
    checks=dict(cosine23=g23['diagnostics']['abc_vs_own_ab_cosine_distance']['mean']<=.030,
        r1_23_ab=g23['r1']>=b23[selected]['r1'],r1_20_ab=g20['r1']>=b20[selected]['r1'],
        r1_23_boq=g23['r1']>=b23['boq']['r1'],boundary23_ab=g23['boundary256_margin']>b23[selected]['boundary256_margin'],
        safety23_ab=g23['safety_vs_selected_ab']['rate']<=.015,safety20_ab=g20['safety_vs_selected_ab']['rate']<=.015)
    return dict(passed=all(checks.values()),checks=checks,selected_b_mode=selection['selected_b_mode'],
        summary_sha256=sha(OUT/'pilot/c_summary.json'),b_selection_sha256=sha(OUT/'b_selection.json'),
        contract_sha256=sha(OUT/'contract.json'))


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
    total = 3 if phase == 'smoke' else 1536; objective = ObjectiveV4(); health = {}; started = time.time()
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
                if phase == 'smoke' and step == 2 and model.c is not None:
                    probe = objective.branch(out['z_abc'], reference, labels, pos, neg)
                    gs, gc = torch.autograd.grad(probe, (out['enhanced'], out['enhanced_for_c']), retain_graph=True)
                    torch.testing.assert_close(gs, .15*gc, atol=1e-10, rtol=1e-5)
                    assert gs.norm() > 0 and torch.isfinite(gs).all()
                    health[name+'_STE'] = dict(ratio=float(gs.norm()/gc.norm()))
                assert torch.isfinite(total_loss)
                total_loss.backward()  # One joint backward, no KL or auxiliary head objective.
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
                    add(name, 'final_counterfactual_ratio', out['final_counterfactual_ratio'])
                    add(name, 's_img', out['s_img'])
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
        if phase == 'pilot_b':
            budget_margin = raws['ab_budget_only']['margin']
            safe_budget = budget_margin > 0
            for name, raw in raws.items():
                damaged = (budget_margin-raw['margin'])[safe_budget] > .008
                metrics[name]['safety_vs_budget'] = dict(rate=float(damaged.mean()), damaged=int(damaged.sum()), safe_count=int(safe_budget.sum()))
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
          comparison='v2 a_v2 original trainer/objective versus v4 a_ref after same smoke batches'))
    assert equal, 'Three-step baseline update drift'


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
                checks=['zero start', 'step2 all active layers', 'pre/final counterfactual energy match error<1e-6',
                        'no KL objective', 'STE=.15',
                        'A/C v2 exact initialization', 'factorial shared spatial and budget head initialization', 'frozen/history metadata']))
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
            from scripts.report_light_abc_v4 import report
            report(OUT)
        print(f'PHASE {phase} COMPLETE', flush=True)

if __name__ == '__main__': main()
