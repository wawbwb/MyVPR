"""Stage reports for five prescribed independently trained aligned arms."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
SETS=('pitts-test','msls-val','nordland-salad')
def read(p):return json.loads(p.read_text())
def build_report(root,filename,arms):
    all_arms=('base_aligned',)+tuple(arms)
    lines=['# Aligned SALAD five-arm single-factor verification','',
        'Baseline: read-only chapter3_salad_official_aligned_v1/base_aligned final weights and results. Every new arm starts independently from the identical seed42 original Meta DINO/SALAD initial tensors, not from the trained baseline or preceding arm. The two phases are experiment ordering, not sequential model fine-tuning.',
        'Locked base protocol:62514places,4epochs/4168updates,60placesx4images,last54places/drop_lastFalse;224bilinear Resize+RandAugment3;BF16 micro60 two-pass GradCache. Frozen DINO blocks0-7,train8-11+norm. Same upstream SALAD float32 Sinkhorn path and no post-cast L2 renormalization. AdamW6e-5/wd9.5e-9;no warmup/no clipping;LinearLR1->.2,total_iters4000 after optimizer,then168updates at1.2e-5. Native MS alpha1/beta50/base0 and cosine miner epsilon.1,no GPS mask. Identical stored aligned place/view/augmentation schedule and restored CPU/CUDA/Python/NumPy RNG per micro.',
        'Only final epoch4 weights are evaluated on322FP32 Pitts-test/MSLS-val/Nordland-SALAD; primary Nordland directly uses official27592DB/2760query lists and GT,+/-1frame,verified Winter DB/Summer queries mapping. No Pitts-val/AmsterTime/legacy Nordland,hashes,extra arms,automatic tuning,checkpoint/seed/EMA selection.',
        'A: frozen indices5/7 extra BF16 caches (main boundary tensor preserved),independent LN,concat1536->128/GELU/128->768,default nonzero initialization,gamma initialized.10 (explicit user approval; original request.05 measured.589% residual). B: original independent EMA768/G32/rho.15 x2/x1 only cluster_features routing;score sees clean spatial features and token sees original final CLS. C1: global/local zero last heads,FP32 z=dust_bin+2*tanh(global+local),upstream Sinkhorn. C2: same baseline architecture,MS+.05*||normalized score-row Gram-I||F^2/64,exactly one separate parameter regularizer backward per full batch AFTER all pass2 micros.','',
        '## Recall and exact hits','','| Model | Dataset | Queries | R@1 | R@5 | R@10 | Net R@1 vs base_aligned |','|---|---|---:|---|---|---|---:|']
    results={};hits={};ids={}
    for arm in all_arms:
        results[arm]={};hits[arm]={};ids[arm]={}
        for name in SETS:
            p=root/arm/(name+'_322.json')
            if not p.exists():lines.append(f'| {arm} | {name} | pending | pending | pending | pending | pending |');continue
            r=read(p);results[arm][name]=r
            with np.load(p.with_suffix('.npz')) as z:hits[arm][name]=z['hits'].copy();ids[arm][name]=z['query_ids'].copy()
            assert hits[arm][name].sum(0).tolist()==r['counts']
            delta=r['counts'][0]-results['base_aligned'][name]['counts'][0]
            cells=[f'{n} ({v:.4f}%)' for n,v in zip(r['counts'][:3],r['recall'][:3])]
            lines.append(f"| {arm} | {name} | {r['queries']} | "+' | '.join(cells)+f' | {delta:+d} |')
    lines+=['','## Paired exact McNemar tests','','| Reference -> candidate | Dataset | Rank | Repairs | Harms | Net | Two-sided p |','|---|---|---:|---:|---:|---:|---:|']
    pairs=[('base_aligned',a) for a in arms]
    if 'arm_b_ema768_decoupled_x1' in arms:pairs.append(('arm_b_ema768_decoupled_x2','arm_b_ema768_decoupled_x1'))
    tests={}
    for a,b in pairs:
        if a not in hits or b not in hits:continue
        for name in SETS:
            if name not in hits[a] or name not in hits[b]:continue
            np.testing.assert_array_equal(ids[a][name],ids[b][name])
            for col,rank in enumerate((1,5,10)):
                p=paired(hits[a][name][:,col],hits[b][name][:,col]);tests[f'{a}->{b}:{name}:R{rank}']=p
                lines.append(f"| {a} -> {b} | {name} | {rank} | {p['win']} | {p['loss']} | {p['net']:+d} | {p['p_two_sided']:.7g} |")
    lines+=['Single seed,uncorrected multiple paired tests;Nordland frames correlated. Report effect sizes and query counts alongside p values.','',
        '## Query-only residual and cluster diagnostics','','| Model | Dataset | A residual mean | B0 residual mean | B1 residual mean | Cluster offdiag cosine | Cluster offdiag square |','|---|---|---:|---:|---:|---:|---:|']
    for arm in all_arms:
        for name in SETS:
            p=root/arm/(name+'_diagnostics.json')
            if not p.exists():continue
            r=read(p)['statistics'];keys=('a_residual_ratio','b0_residual_ratio','b1_residual_ratio','cluster_cosine','cluster_squared')
            cells=[f"{r[k]['mean']:.8g}" if k in r else 'n/a' for k in keys]
            lines.append(f'| {arm} | {name} | '+' | '.join(cells)+' |')
    lines+=['','## Learned parameter diagnostics','','| Model | gamma mean | gamma std | gamma max abs | dust_bin | Score prototype offdiag squared mean | Ortho loss |','|---|---:|---:|---:|---:|---:|---:|']
    for arm in all_arms:
        p=root/arm/'parameter_diagnostics.json'
        if not p.exists():continue
        r=read(p);g=r.get('gamma',{})
        cells=[f"{g[k]:.8g}" if k in g else 'n/a' for k in ('mean','std','max_abs')]
        cells += [f"{r[k]:.8g}" for k in ('dust_bin','offdiagonal_cosine_squared_mean','ortho_loss')]
        lines.append(f'| {arm} | '+' | '.join(cells)+' |')
    lines+=['','## Dynamic dustbin diagnostics (query images only)','','| Model | Dataset | Effective z mean | Across-image mean std | Mean within-image spatial std | Combined z std | Mean dustbin absorption probability | Mean total dustbin mass |','|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in all_arms:
        if arm not in ('base_aligned','arm_c1_adaptive_dustbin'):continue
        for name in SETS:
            p=root/arm/(name+'_diagnostics.json')
            if not p.exists():continue
            d=read(p);r=d['dynamic_z'];st=d['statistics']
            cells=[f"{r[k]:.8g}" for k in ('mean','across_image_mean_std','mean_within_image_spatial_std','combined_std')]
            cells += [f"{st[k]['mean']:.8g}" for k in ('dustbin_mean_probability','dustbin_total_probability_mass')]
            lines.append(f'| {arm} | {name} | '+' | '.join(cells)+' |')
    lines+=['Sinkhorn row marginals constrain total dustbin mass. Dynamic spatial redistribution and retrieval performance must be examined jointly; a mean dustbin probability alone does not demonstrate freely increased/decreased rejection.','',
        '## Efficiency','','| Model | Trainable M | Added parameters | Training min | Peak allocated MiB | FP32 batch1 ms |','|---|---:|---:|---:|---:|---:|']
    base=read(root/'base_aligned/complete.json')['trainable_parameters'] if (root/'base_aligned/complete.json').exists() else 29770177
    for arm in all_arms:
        cp=root/arm/'complete.json';lp=root/arm/'latency.json';c=read(cp) if cp.exists() else None;l=read(lp) if lp.exists() else None
        cells=[f"{c['trainable_parameters']/1e6:.6f}" if c else 'pending',str(c['trainable_parameters']-base) if c else 'pending',f"{c['training_seconds']/60:.3f}" if c else 'pending',f"{c['peak_allocated_MiB']:.3f}" if c else 'pending',f"{l['ms_mean']:.4f}" if l else 'pending']
        lines.append(f'| {arm} | '+' | '.join(cells)+' |')
    lines+=['Historical baseline efficiency is reused read-only. Shared-GPU latency can fluctuate; C2 has identical inference operations to baseline, so measured timing differences are not an architectural acceleration.','', '## Current R@1 findings','']
    for arm in arms:
        changes=[f"{name}:{results[arm][name]['counts'][0]-results['base_aligned'][name]['counts'][0]:+d}" for name in SETS if name in results[arm]]
        if changes:lines.append('- '+arm+' -> baseline differences: '+', '.join(changes)+'.')
    (root/filename).write_text('\n'.join(lines)+'\n')
    (root/(filename.replace('.md','_paired.json'))).write_text(json.dumps(tests,indent=2))
