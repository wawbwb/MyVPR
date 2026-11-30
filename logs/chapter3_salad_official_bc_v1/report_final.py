"""Matched BC and same-weight A readout report, no digest operations."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
SETS=('pitts-test','msls-val','nordland')
ARMS=('salad_base','arm_a','arm_a_off','arm_b','arm_bc_margin')
def read(p):return json.loads(p.read_text())

def build_report(root):
    lines=['# SALAD matched four-epoch B / BC-margin experiment','',
        'Historical baseline and trained A are read-only. Only B and BC-margin are independently trained afresh. No downloads, hashes, AmsterTime or Pitts-val evaluation. Only final epoch4 checkpoint is evaluated; no public-test checkpoint/seed/EMA selection.',
        '62514 GSV places per epoch,4epochs/4168updates;60placesx4images,drop_last=False (last216images),micro60 BF16 two-pass GradCache. Train224 with bilinear Resize and RandAugment3; final322 FP32. Frozen DINO blocks0-7, train8-11+norm and original SALAD8448-d. AdamW6e-5,wd1e-4,warmup200 then linear to1.2e-5,clip1,seed42. MS alpha1,beta50,base0,cosine miner epsilon.1,GPS50m. Original saved place/view/augmentation schedule and SALAD initialization retained.',
        'B: two independent original EMARes768/G32/rho.15, strictly zero output projections. BC-margin has exactly the same architecture and initial tensors; only add .02*mean(relu(abs(offdiag(Fhat@Fhat.T))-.15)^2). Penalty is per-image and added in pass2 weighted micro_bs/full_bs. CLS remains unchanged. No Anchored-CCF in either new arm.',
        'Nordland uses exactly the previous local Patch-NetVLAD mirror with author-provided pseudo-UTM25m labels (27592queries), NOT SALAD VPR-Bench split; do not compare directly with paper Nordland values.','',
        '## Recall and exact hits','','| Model | Dataset | Queries | R@1 | R@5 | R@10 | R@1 delta vs base |','|---|---|---:|---|---|---|---:|']
    results={};hits={};ids={}
    for arm in ARMS:
        results[arm]={};hits[arm]={};ids[arm]={}
        for name in SETS:
            p=root/arm/(name+'_322.json')
            if not p.exists():
                lines.append(f'| {arm} | {name} | pending | pending | pending | pending | pending |');continue
            x=read(p);results[arm][name]=x
            with np.load(p.with_suffix('.npz')) as z:
                hits[arm][name]=z['hits'].copy();ids[arm][name]=z['query_ids'].copy()
            assert hits[arm][name].sum(0).tolist()==x['counts']
            d=x['counts'][0]-results['salad_base'][name]['counts'][0]
            cells=[f'{v} ({percent:.4f}%)' for v,percent in zip(x['counts'][:3],x['recall'][:3])]
            lines.append(f"| {arm} | {name} | {x['queries']} | "+' | '.join(cells)+f' | {d:+d} |')
    lines+=['','## Paired McNemar exact tests','','| Reference -> candidate | Dataset | Rank | Repairs | Harms | Net | Two-sided p |','|---|---|---:|---:|---:|---:|---:|']
    pairs=[('salad_base','arm_a'),('arm_a_off','arm_a'),('salad_base','arm_a_off'),('salad_base','arm_b'),('arm_b','arm_bc_margin'),('salad_base','arm_bc_margin')]
    tests={}
    for a,b in pairs:
        for name in SETS:
            if name not in hits[a] or name not in hits[b]:continue
            np.testing.assert_array_equal(ids[a][name],ids[b][name])
            for col,rank in enumerate((1,5,10)):
                p=paired(hits[a][name][:,col],hits[b][name][:,col]);tests[f'{a}->{b}:{name}:R{rank}']=p
                lines.append(f"| {a} -> {b} | {name} | {rank} | {p['win']} | {p['loss']} | {p['net']:+d} | {p['p_two_sided']:.7g} |")
    lines+=['','## A parameter update audit','',
        'Initial tensors are recreated with the identical seed42 constructor order. Norm alone does not prove learning: both the final norm and absolute/relative update from initialization are reported. Relative update is undefined for zero-initialized outputs; use their absolute update and RMS.','',
        '| A parameter | Initial norm | Final norm | Update norm | Relative update | Final RMS |','|---|---:|---:|---:|---:|---:|']
    p=root/'a_parameter_audit.json'
    if p.exists():
        for name,r in read(p)['parameters'].items():
            relative='zero initial' if r['relative_update'] is None else f"{r['relative_update']:.7g}"
            lines.append(f"| {name} | {r['initial_norm']:.7g} | {r['final_norm']:.7g} | {r['update_norm']:.7g} | {relative} | {r['final_rms']:.7g} |")
    lines+=['','## A readout mechanism (query images only)','','| Dataset | Anchor raw RMS | Conditional addition RMS | Combined raw RMS | Residual ratio | abs(raw)>1 fraction | Linear approximation error | Descriptor L2 on/off |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in SETS:
        p=root/'arm_a_off'/(name+'_mechanism.json')
        if not p.exists():continue
        r=read(p);keys=('anchor_raw_rms','addition_rms','raw_rms','residual_ratio','raw_abs_over_1','linear_relative_error','descriptor_L2_on_off')
        lines.append(f'| {name} | '+' | '.join(f"{r[k]['mean']:.8g}" for k in keys)+' |')
    lines+=['Normal A and A-off use the SAME trained DINO and SALAD tensors. A-off bypasses only the inference residual. Their paired flips quantify the direct forward readout effect. Baseline versus A-off reflects the remaining jointly trained backbone/head trajectory difference; it does not by itself identify a unique gradient cause. Small learned zero-output projections/low raw RMS can explain a small forward residual; norms alone cannot establish why the optimizer learned those values.','',
        '## Cluster and B diagnostics (query images only)','','| Model | Dataset | Signed offdiag cosine | Squared offdiag mean | abs(cos)>.15 fraction | B0 residual ratio | B1 residual ratio |','|---|---|---:|---:|---:|---:|---:|']
    for arm in ('salad_base','arm_b','arm_bc_margin'):
        for name in SETS:
            p=root/arm/(name+'_clusters.json')
            if not p.exists():continue
            r=read(p);ratios=r['residuals'];fraction=r.get('absolute_cosine_over_015_fraction')
            fields=[f"{r['signed_offdiagonal_cosine_mean']:.8g}",f"{r['offdiagonal_squared_mean']:.8g}",'pending' if fraction is None else f'{fraction:.8g}']
            fields += [f"{ratios[k]['mean']:.8g}" if k in ratios else '0' for k in ('b.0','b.1')]
            lines.append(f'| {arm} | {name} | '+' | '.join(fields)+' |')
    lines+=['','## Efficiency','','| Model | Trainable M | FP32 batch1 ms | Training min | Peak allocated MiB |','|---|---:|---:|---:|---:|']
    for arm in ('salad_base','arm_b','arm_bc_margin'):
        cp=root/arm/'complete.json';lp=root/arm/'latency.json';c=read(cp) if cp.exists() else None;l=read(lp) if lp.exists() else None
        fields=[f"{c['trainable_parameters']/1e6:.6f}" if c else 'pending',f"{l['ms_mean']:.4f}" if l else 'pending',f"{c['training_seconds']/60:.3f}" if c else 'pending',f"{c['peak_allocated_MiB']:.3f}" if c else 'pending']
        lines.append(f'| {arm} | '+' | '.join(fields)+' |')
    lines+=['B and BC-margin have identical inference computation/parameter counts; shared-GPU measured latency can fluctuate. Single seed, uncorrected p values, and Nordland sequential-query dependence limit significance claims. No automated tuning or retraining based on these test results.','', '## Current incremental findings','']
    for a,b in pairs:
        changes=[f"{name}: {results[b][name]['counts'][0]-results[a][name]['counts'][0]:+d}" for name in SETS if name in results[a] and name in results[b]]
        if changes:lines.append(f'- {a} -> {b} R@1 counts: '+', '.join(changes)+'.')
    (root/'final_report.md').write_text('\n'.join(lines)+'\n')
    (root/'paired_results.json').write_text(json.dumps(tests,indent=2))
