"""Four-model matched report with explicit primary/legacy Nordland directions."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('salad_base','arm_b','arm_a_spclf','arm_b_f128')
SETS=('pitts-test','msls-val','nordland-salad','nordland-legacy')
def read(p):return json.loads(p.read_text())
def build_report(root):
    lines=['# SALAD SP-CLF / F128 single-factor experiments','',
        'Historical baseline and B weights/directories are read-only. Only arm_a_spclf and arm_b_f128 are trained, from original local Meta DINO and the exact same seed42 SALAD initial tensors. No hashes/downloads, Pitts-val/AmsterTime evaluation, extra runs, or intermediate public checkpoint selection.',
        'Protocol:62514GSVplaces per epoch,4epochs/4168updates;60placesx4images,drop_last=False,micro60 BF16 exact two-pass GradCache; train224 bilinear Resize+RandAugment3,final322 FP32. Frozen blocks0-7; train8-11+norm. AdamW6e-5/wd1e-4,warmup200 then linear to1.2e-5,clip1,seed42. Standard GPS50m MS(alpha1,beta50,base0) + cosine MSMiner(epsilon.1). No Anchored-CCF, orthogonal, anchor, or retrieval-margin loss.',
        'SP-CLF fuses indices8/10/11, NOT layers7/9/11: new LN on indices8/10, native final LN on index11, trainable3x768 logits[-2.2,-2.2,0]. This requested initial mixture is intentionally not an identity initialization. CLS remains original final-norm CLS.',
        'F128: two independent EMARes128/G16/rho.15 after SALAD.cluster_features, strict zero output projections; score, dustbin/Sinkhorn and global token branches retain original structure and clean768-d inputs. These branches are trainable and may learn different weights; unchanged architecture/input routing does not mean fixed training trajectories.','',
        'Initialization provenance: no standalone initial SALAD checkpoint exists in the sealed baseline directory. The original seed42 constructor is replayed exactly; new common DINO/SALAD tensors are checked elementwise against it. Baseline schedule/place IDs and view/augmentation seed rule are reused without change.', '', '## Nordland protocol and provenance','',
        'Primary: Winter gallery27592 frames; Summer query frames0,10,...,27590 (2760). Positives have abs(frame difference)<2, exactly+/-1 frame. The local directory names are reversed seasonally: queries contains Winter, database contains Summer, verified visually at0/6000/15000/25000. Frame indices are read from provided filenames and checked against the complete aligned0..27591 sequence.',
        'Official SALAD dbImages/qImages/gt.npy and NordlandDataset.py were downloaded at user request into official_nordland/. All2760 official positive sets exactly match the implemented sampling/tolerance; all27592 database IDs match. Thus missing metadata has been resolved and does not require restarting inference/training. Official ref/query filenames do not encode season; seasonal direction follows user specification and local visual evidence. Pixel equivalence with the official VPR-Bench image archive is not verified, which is not evidence of a corrupt local dataset. Official loader: https://github.com/serizba/salad/blob/main/dataloaders/val/NordlandDataset.py .',
        'Appendix: historical Summer-gallery/Winter-query27592 protocol with provided pseudo-UTM25m positives (approximately+/-10 frames), unchanged. Primary and appendix differ in direction, query sampling, and tolerance; their percentages cannot be directly subtracted as model gains.','',
        '## Main recalls and exact hits','','| Model | Dataset | Queries | R@1 | R@5 | R@10 | Delta R@1 count vs base |','|---|---|---:|---|---|---|---:|']
    # Active inference may have loaded the earlier equivalent fallback metadata before download.
    # Overlay only provenance, never predictions/GT/hits, after official all-query comparison.
    audit=root/'official_nordland/comparison.json'
    if audit.exists() and read(audit)['all2760_positive_sets_match_current_fallback_exactly']:
        for arm in ARMS:
            target=root/arm/'nordland-salad_322.json'
            if target.exists():
                result=read(target)
                result['protocol']['official_precomputed_index_available']=True
                result['protocol']['official_index_note']='Official SALAD metadata now downloaded; all2760 GT sets and database frame indices match exactly. Frame mapping remains unchanged; official filenames alone do not identify season.'
                target.write_text(json.dumps(result,indent=2))
    results={};hits={};ids={}
    for arm in ARMS:
        results[arm]={};hits[arm]={};ids[arm]={}
        for name in SETS:
            p=root/arm/(name+'_322.json')
            if not p.exists():
                lines.append(f'| {arm} | {name} | pending | pending | pending | pending | pending |');continue
            r=read(p);results[arm][name]=r
            with np.load(p.with_suffix('.npz')) as z:hits[arm][name]=z['hits'].copy();ids[arm][name]=z['query_ids'].copy()
            assert hits[arm][name].sum(0).tolist()==r['counts']
            delta=r['counts'][0]-results['salad_base'][name]['counts'][0]
            cells=[f"{n} ({v:.4f}%)" for n,v in zip(r['counts'][:3],r['recall'][:3])]
            lines.append(f"| {arm} | {name} | {r['queries']} | "+' | '.join(cells)+f' | {delta:+d} |')
    lines+=['','## Baseline versus paper Nordland reference','']
    if 'nordland-salad' in results['salad_base']:
        r=results['salad_base']['nordland-salad'];diff=r['recall'][0]-76.
        lines.append(f"Read-only baseline local-fallback primary Nordland R@1={r['counts'][0]}/{r['queries']}={r['recall'][0]:.4f}%, difference from requested paper76.0% reference {diff:+.4f} percentage points. This is a comparison, not a performance guarantee or proof that mirror/preprocessing equals VPR-Bench.")
    else:lines.append('Pending read-only baseline primary-protocol inference.')
    lines+=['','## Exact paired McNemar tests','','| Reference -> candidate | Dataset | Rank | Repairs | Harms | Net | Two-sided p |','|---|---|---:|---:|---:|---:|---:|']
    pairs=[('salad_base','arm_a_spclf'),('salad_base','arm_b_f128'),('arm_b','arm_b_f128')];tests={}
    for a,b in pairs:
        for name in SETS:
            if name not in hits[a] or name not in hits[b]:continue
            np.testing.assert_array_equal(ids[a][name],ids[b][name])
            for col,rank in enumerate((1,5,10)):
                p=paired(hits[a][name][:,col],hits[b][name][:,col]);tests[f'{a}->{b}:{name}:R{rank}']=p
                lines.append(f"| {a} -> {b} | {name} | {rank} | {p['win']} | {p['loss']} | {p['net']:+d} | {p['p_two_sided']:.7g} |")
    lines+=['Single seed; p values uncorrected. Nordland frames are correlated, so query-wise binomial p values do not establish independent sequence-level significance.','',
        '## SP-CLF final layer weights (across768channels)','','| Block index | Mean softmax weight | Population std |','|---|---:|---:|']
    p=root/'arm_a_spclf/layer_weights.json'
    if p.exists():
        r=read(p)
        for i,m,s in zip(r['indices'],r['mean'],r['std']):lines.append(f'| {i} | {m:.8f} | {s:.8f} |')
    else:lines.append('| pending | pending | pending |')
    lines+=['','## Query-only mechanism diagnostics','','| Model | Dataset | Signed offdiag cosine | Squared offdiag mean | Nonlast/fused norm | Nonlast/weighted-last norm | B0 residual | B1 residual |','|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for name in SETS[:3]:
            p=root/arm/(name+'_clusters.json')
            if not p.exists():continue
            r=read(p);sp=r.get('spclf_contribution',{});res=r.get('residuals',{})
            values=[f"{r['signed_offdiagonal_cosine_mean']:.8g}",f"{r['offdiagonal_squared_mean']:.8g}"]
            values += [f"{sp[k]['mean']:.8g}" if k in sp else 'n/a' for k in ('nonlast_to_fused','nonlast_to_last')]
            values += [f"{res.get('f128.'+str(i),res.get('b.'+str(i),{}))['mean']:.8g}" if 'f128.'+str(i) in res or 'b.'+str(i) in res else 'n/a' for i in (0,1)]
            lines.append(f'| {arm} | {name} | '+' | '.join(values)+' |')
    lines+=['Nonlast contribution is per-query Frobenius norm of the summed weighted indices8/10 features divided by fused features (or weighted index11 features). It is not an additive causal attribution or merely the softmax weight sum. Primary Nordland diagnostics use only2760Summer queries.','',
        '## Efficiency','','| Model | Trainable M | FP32 batch1 ms | Training min | Peak allocated MiB |','|---|---:|---:|---:|---:|']
    for arm in ARMS:
        cp=root/arm/'complete.json';lp=root/arm/'latency.json';c=read(cp) if cp.exists() else None;l=read(lp) if lp.exists() else None
        cells=[f"{c['trainable_parameters']/1e6:.6f}" if c else 'pending',f"{l['ms_mean']:.4f}" if l else 'pending',f"{c['training_seconds']/60:.3f}" if c else 'pending',f"{c['peak_allocated_MiB']:.3f}" if c else 'pending']
        lines.append(f'| {arm} | '+' | '.join(cells)+' |')
    lines+=['Historical efficiency values reused from original runs; shared-GPU timing can fluctuate. Compare theoretical structure/parameter differences separately from measured latency.','', '## Incremental R@1 findings','']
    for a,b in pairs:
        changes=[f"{name}: {results[b][name]['counts'][0]-results[a][name]['counts'][0]:+d}" for name in SETS if name in results[a] and name in results[b]]
        if changes:lines.append(f'- {a} -> {b}: '+', '.join(changes)+'.')
    (root/'final_report.md').write_text('\n'.join(lines)+'\n');(root/'paired_results.json').write_text(json.dumps(tests,indent=2))
