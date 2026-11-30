"""Five-reference CAR attribution table and final-query cosine diagnostics."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('arm_base','arm_ab','arm_v4ab_car','arm_v1ab_ci','arm_v1ab_ortho002')
DATA=('pitts-val','pitts-test','msls-val')
def read(p):return json.loads(p.read_text())

def build_report(root):
    results={};hits={}
    lines=['# Frozen DINO CAR attribution v5','',
        'New training: arm_v1ab_ci (CI,pure MS),arm_v1ab_ortho002 (no CI,MS+.02 ortho). Reuse v1base/AB,v4AB+CAR(.1) metrics/hits/latency only;no weights copied or retrained. Original Meta DINO12blocks+norm frozen/eval/no_grad;official SALAD architecture under user protocol,not full paper/checkpoint reproduction.',
        'seed42,2000 liveGSV280 updates,exactv1 schedule,8448-d unit descriptors,final2000 weights322 three-set evaluation only. No C1/C2,margin/anchor loss,hashes/downloads.','']
    if (root/'contract.json').exists():
        c=read(root/'contract.json');lines += [f"Batch {c['batch_places']} places x4 views,microbatch{c['microbatch']},one full-batch loss/backward/update. AdamW3e-4/wd1e-3,warmup100/cosine0,clip1.",'']
    lines += ['| Model | Source | Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |','|---|---|---:|---|---|---|---:|']
    for arm in ARMS:
        results[arm]={};hits[arm]={};cells=[]
        p=root/arm/'complete.json';params=f"{read(p)['parameters']/1e6:.6f}" if p.exists() else 'pending'
        for ds in DATA:
            p=root/arm/(ds+'_322.json')
            if not p.exists():cells.append('pending');continue
            r=read(p);results[arm][ds]=r
            with np.load(p.with_suffix('.npz')) as z:
                assert z['hits'].sum(0).tolist()==r['counts'];hits[arm][ds]=z['hits'].copy()
            cells.append(f"{r['counts'][0]}/{r['queries']} ({r['recall'][0]:.4f}%)")
        p=root/arm/'latency.json';latency=f"{read(p)['ms_mean']:.3f}" if p.exists() else 'pending'
        source='v1 reused' if arm in ARMS[:2] else 'v4 reused' if arm=='arm_v4ab_car' else 'new'
        lines.append(f'| {arm} | {source} | {params} | '+' | '.join(cells)+f' | {latency} |')
    lines += ['','## R@1/5/10','','| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |','|---|---|---|---|']
    for arm in ARMS:
        for ds,r in results[arm].items():lines.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(x,4) for x in r['recall'][:3]]} |")
    lines += ['','## Paired query flips','','| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |','|---|---|---:|---:|---:|---:|']
    pairs=[(a,b) for a in ARMS[:2] for b in ARMS[2:]]+[('arm_v4ab_car','arm_v1ab_ci'),('arm_v4ab_car','arm_v1ab_ortho002'),('arm_v1ab_ci','arm_v1ab_ortho002')]
    pair_results={}
    for a,b in pairs:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            with np.load(root/a/(ds+'_322.npz')) as x,np.load(root/b/(ds+'_322.npz')) as y:np.testing.assert_array_equal(x['query_ids'],y['query_ids'])
            r=paired(hits[a][ds][:,0],hits[b][ds][:,0]);pair_results[f'{a}->{b}:{ds}']=r
            lines.append(f"| {a} -> {b} | {ds} | {r['win']} | {r['loss']} | {r['net']:+d} | {r['p_two_sided']:.6g} |")
    lines += ['','## Final query cluster redundancy,322 FP32','','| Model | Dataset | Queries | Signed offdiag cosine mean | Squared offdiag mean |','|---|---|---:|---:|---:|']
    p=root.parent/'chapter3_frozen_dino_salad_v1/error_diagnosis/summary.json'
    if p.exists():
        original=read(p)
        for arm in ARMS[:2]:
            for ds in ('pitts-test','msls-val'):
                x=original[ds]['models'][arm]['OT'];lines.append(f"| {arm} | {ds} | {original[ds]['queries']} | {x['cluster_cosine']['mean']:.8f} | not recorded |")
    for arm in ARMS[2:]:
        for ds in ('pitts-test','msls-val'):
            p=root/arm/(ds+'_cluster_diagnosis.json')
            if p.exists():
                x=read(p);lines.append(f"| {arm} | {ds} | {x['queries']} | {x['cosine_mean']:.8f} | {x['off_diagonal_square_mean']:.8f} |")
    lines += ['','## Scope and attribution','',
        'A rho.25/B2independent EMA rho.15,originalCLS/score/Sinkhorn/dustbin unchanged. CI-only adds unchanged v4 LN128/Linear64x64/GELU/zeroLinear128x128/rho.15 before cluster norm,20,800params. Ortho-only has no interaction parameters,3,822,083params like v1AB.',
        'CI-only train loss strictly MS;no orthogonal Gram computed,ortho logNone,weighted contribution0. Ortho-only per-image FP32Gram penalties returned explicitly through checkpoint,concatenated overfull128 then averaged atweight.02. All64*63offdiagonal squared entries,diagonal excluded. Standard inference does not compute orthogonal loss.',
        'A/B/SALAD init matchesv1 and CI init matchesv4 directly. Both zero-step descriptors match original SALAD;original128x64 cluster flatten preserved. Orthogonal/identical basis tests0/1 and3step finite trainable gradients/frozen DINOgradNone checks pass.',
        'AB->CI-only isolates network atlambda0;AB->ortho002 isolates.02 regularizer absentnetwork. CI-only vsreusedv4 isolates adding.1 regularization withnetwork. Ortho002 vsv4 changes BOTH network andweight,so is not same-architecture evidence of lowering.1to.02 or a complete fixed-weight2x2.',
        'Final-query signed/squared means follow v1diagnosis layout and per-cluster normalization,all6816/740queries. Signed mean alone does not establish harmful redundancy;lower cosine alone does not establish useful retrieval gain.',
        'Dropout.3/checkpoint RNG preserved;CPU/CUDA/Python/NumPy random states saved for resume. No intermediate public checkpoint/seed/EMA selection. Single-seed pairedp uncorrected. Full-modelFP32 batch1 latency onsharedGPU;reference latency reused.Historical sources/weights read-only.']
    (root/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (root/'paired_results.json').write_text(json.dumps(pair_results,indent=2))
