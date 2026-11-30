"""Final-only four-row ablation, exact McNemar/binomial paired query tests."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('salad_base','arm_a','arm_ab','arm_abc')
def read(p):return json.loads(p.read_text())
def build_report(root):
    sets=read(root/'evaluation_sets.json')['sets'] if (root/'evaluation_sets.json').exists() else ['pitts-test','msls-val']
    results={};hits={}
    lines=['# SALAD official-protocol A / AB / ABC ablation v1','',
        'Baseline uses read-only final epoch4 weights from chapter3_salad_official_base; never retrained or modified. New arms start independently from original Meta DINO and exactly the same seeded initial SALAD weights. No downloads, hashes, Pitts-val evaluation, or intermediate test-based checkpoint/EMA/seed selection.',
        'All train:62514places exactly once each of4epochs/4168updates,60placesx4images (last54places), micro60BF16 GradCache, train224 RandAugment3 bilinear, final322FP32. Frozen blocks0-7; train8-11+norm. AdamW6e-5/wd1e-4, warmup200 then linear to1.2e-5, clip1. MS alpha1/beta50/base0, cosine miner epsilon.1, GPS50m filter. Same baseline schedule/index/view and augmentation rule, saved CPU/CUDA RNG for dropout replay.',
        'A: unchanged sealed full1229698parameter CleanCRG/AnchoredCCF, L12-only anchor plus true rawL8/rawL10/postnormL12 ConditionalComplement, rho.05, zero output projections. CLS passes directly. B: two independent original768-channel/G32 EMARes blocks, rho.15, zero outputs. C: same AB architecture/initialization; only MS+.02 offdiag64clusterGram squared. Pass2 adds per-image ortho weighted by micro_bs/full_bs, one full-batch MS derivative and one optimizer update.',
        'These retain the baseline user-specified deviations from official public code (weight decay,warmup,GPS filter); this is internally matched ablation, not a claim of all-settings paper reproduction.','']
    if (root/'benchmark_inventory.json').exists():
        lines+=['## Added benchmark validation','']
        for name,x in read(root/'benchmark_inventory.json').items():
            if x['valid']:lines.append(f"- {name}: {x['references']}references, {x['queries']}queries. {x['protocol']['name']}. {x['checks']}")
            else:lines.append(f"- {name}: skipped, {x['reason']}")
        lines+=['Nordland is the existing Patch-NetVLAD mirror with author-provided pseudo-UTM25m labels, approximately10frames; it is NOT the SALAD VPR-Bench split with precomputedGT, so do not compare its R@1 directly to paper76.0. No new coordinates or labels assigned.',
            'AmsterTime uses the official local image_pairs.csv, both old->new/new->old and combined2462directional queries, following author evaluation code. Directions reuse1231physical pairs; combined p values are descriptive, with direction-specific tests also supplied.',
            'Protocol sources: https://github.com/serizba/salad/blob/main/dataloaders/val/NordlandDataset.py ; https://github.com/gmberton/VPR-datasets-downloader#nordland ; https://github.com/seyrankhademi/AmsterTime/blob/master/amstertime/eval.py','']
    lines+=['## Recall and exact hits','','| Model | Dataset | Queries | R@1 | R@5 | R@10 | Delta R@1 vs base |','|---|---|---:|---|---|---|---:|']
    for arm in ARMS:
        results[arm]={};hits[arm]={}
        for name in sets:
            p=root/arm/(name+'_322.json')
            if not p.exists():lines.append(f'| {arm} | {name} | pending | pending | pending | pending | pending |');continue
            r=read(p);results[arm][name]=r
            with np.load(p.with_suffix('.npz')) as z:
                hits[arm][name]=z['hits'].copy();assert z['hits'].sum(0).tolist()==r['counts']
            delta=r['counts'][0]-results['salad_base'][name]['counts'][0] if name in results.get('salad_base',{}) else 0
            cells=[f'{n} ({v:.4f}%)' for n,v in zip(r['counts'][:3],r['recall'][:3])]
            lines.append(f"| {arm} | {name} | {r['queries']} | "+' | '.join(cells)+f' | {delta:+d} |')
            if name=='amstertime':
                for direction in ('old_to_new','new_to_old'):
                    d=r[direction];cells=[f'{n} ({v:.4f}%)' for n,v in zip(d['counts'][:3],d['recall'][:3])]
                    lines.append(f"| {arm} | AmsterTime {direction} | {d['queries']} | "+' | '.join(cells)+' | see combined |')
    lines+=['','## Training and efficiency','','| Model | Trainable M | FP32 batch1 latency ms | Train minutes | Peak allocated MiB |','|---|---:|---:|---:|---:|']
    for arm in ARMS:
        p=root/arm/'complete.json';c=read(p) if p.exists() else None
        p=root/arm/'latency.json';l=read(p) if p.exists() else None
        lines.append(f"| {arm} | "+' | '.join([f"{c['trainable_parameters']/1e6:.6f}" if c else 'pending',f"{l['ms_mean']:.3f}" if l else 'pending',f"{c['training_seconds']/60:.2f}" if c else 'pending',f"{c['peak_allocated_MiB']:.2f}" if c else 'pending'])+' |')
    lines+=['AB and ABC have identical inference operations and parameter counts; separate shared-GPU latency measurements can fluctuate and do not imply a theoretical latency difference. Baseline efficiency values reused from its own run.','',
        '## Cluster redundancy and residual activity (query images only; Amster both directions)','','| Model | Dataset | Signed offdiag cosine | Squared offdiag mean | A mean ratio | B0 mean ratio | B1 mean ratio |','|---|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for name in sets:
            p=root/arm/(name+'_clusters.json')
            if not p.exists():continue
            r=read(p);activity=r['residuals'];cells=[f"{activity[k]['mean']:.6f}" if k in activity else '0' for k in ('a','b.0','b.1')]
            lines.append(f"| {arm} | {name} | {r['signed_offdiagonal_cosine_mean']:.8f} | {r['offdiagonal_squared_mean']:.8f} | "+' | '.join(cells)+' |')
    lines+=['','## Exact paired McNemar tests (two-sided binomial on discordant queries)','','| Reference -> candidate | Dataset | Rank | Wins | Losses | Net | p |','|---|---|---:|---:|---:|---:|---:|']
    pairs=[('salad_base','arm_a'),('arm_a','arm_ab'),('arm_ab','arm_abc'),('salad_base','arm_ab'),('salad_base','arm_abc')];paired_results={}
    for a,b in pairs:
        for name in sets:
            if name not in hits[a] or name not in hits[b]:continue
            with np.load(root/a/(name+'_322.npz')) as x,np.load(root/b/(name+'_322.npz')) as y:
                np.testing.assert_array_equal(x['query_ids'],y['query_ids'])
                comparisons={'combined':(hits[a][name],hits[b][name])}
                if name=='amstertime':comparisons.update({k:(x[k],y[k]) for k in ('old_to_new','new_to_old')})
                for direction,(h0,h1) in comparisons.items():
                    for col,rank in enumerate((1,5,10)):
                        p=paired(h0[:,col],h1[:,col]);key=f'{a}->{b}:{name}:{direction}:R{rank}';paired_results[key]=p
                        lines.append(f"| {a} -> {b} | {name} {direction} | {rank} | {p['win']} | {p['loss']} | {p['net']:+d} | {p['p_two_sided']:.6g} |")
    lines+=['','## Incremental R@1 analysis','']
    for a,b in pairs[:3]:
        changes=[f"{name} {results[b][name]['counts'][0]-results[a][name]['counts'][0]:+d}" for name in sets if name in results[a] and name in results[b]]
        if changes:lines.append(f"- {a} -> {b}: "+'; '.join(changes)+'.')
    lines+=['Single seed; p values uncorrected for multiple comparisons. Nordland sequential queries are correlated. Cluster cosine reduction alone is not proof of removing harmful redundancy; interpret together with retrieval flips. A/B/C changes are conditional on preceding modules and this matched joint-training protocol. No automated test-result-dependent retraining, tuning or stopping.']
    (root/'final_report.md').write_text('\n'.join(lines)+'\n')
    (root/'paired_results.json').write_text(json.dumps(paired_results,indent=2))
