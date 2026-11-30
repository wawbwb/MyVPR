"""Five-row CAR report plus independent final-query redundancy diagnostics."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('arm_base','arm_a','arm_ab','arm_car','arm_v1ab_car')
DATA=('pitts-val','pitts-test','msls-val')
def read(path):return json.loads(path.read_text())

def build_report(root):
    hits={};results={}
    lines=['# Frozen DINO CAR-SALAD: two-arm verification','',
        'Only arm_car and arm_v1ab_car are newly trained. v1 base/A/AB results, query hits and latency are reused without checkpoint copying/training. Frozen original Meta DINOv2-B/14; repository official SALAD aggregation architecture under user training protocol, not a published checkpoint or full paper reproduction.',
        'seed42,2000 live GSV280 steps, exact v1 place/view schedule; GPS50m MS+.1*mean(squared offdiagonal normalized-cluster Gram);8448-d unit descriptors, final2000 weights at322 only. All12 DINO blocks and norm frozen/eval/no_grad. No C1/C2, margin/anchor loss, hashes or downloads.','']
    if (root/'contract.json').exists():
        c=read(root/'contract.json')
        lines += [f"Common batch: {c['batch_places']} places x4 views; microbatch {c['microbatch']}; one full-batch loss/backward/update. AdamW3e-4/wd1e-3,warmup100/cosine0,clip1.",'']
    lines += ['| Model | Source | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |',
              '|---|---|---:|---|---|---|---:|']
    for arm in ARMS:
        results[arm]={};hits[arm]={};cells=[]
        p=root/arm/'complete.json'
        params=f"{read(p)['parameters']/1e6:.6f}" if p.exists() else 'pending'
        for ds in DATA:
            p=root/arm/(ds+'_322.json')
            if not p.exists():cells.append('pending');continue
            r=read(p);results[arm][ds]=r
            with np.load(p.with_suffix('.npz')) as z:
                assert z['hits'].sum(0).tolist()==r['counts'];hits[arm][ds]=z['hits'].copy()
            cells.append(f"{r['counts'][0]}/{r['queries']} ({r['recall'][0]:.4f}%)")
        p=root/arm/'latency.json';timing=f"{read(p)['ms_mean']:.3f}" if p.exists() else 'pending'
        source='v1 reused' if arm in ARMS[:3] else 'new'
        lines.append(f'| {arm} | {source} | {params} | '+' | '.join(cells)+f' | {timing} |')
    lines += ['','## R@1/5/10','','| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |','|---|---|---|---|']
    for arm in ARMS:
        for ds,r in results[arm].items():lines.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(x,4) for x in r['recall'][:3]]} |")
    lines += ['','## Paired query flips','','| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |','|---|---|---:|---:|---:|---:|']
    pairs=[('arm_base','arm_car'),('arm_ab','arm_v1ab_car'),('arm_base','arm_v1ab_car'),('arm_base','arm_a'),('arm_a','arm_ab'),('arm_car','arm_v1ab_car')]
    paired_results={}
    for a,b in pairs:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            with np.load(root/a/(ds+'_322.npz')) as x,np.load(root/b/(ds+'_322.npz')) as y:np.testing.assert_array_equal(x['query_ids'],y['query_ids'])
            r=paired(hits[a][ds][:,0],hits[b][ds][:,0]);paired_results[f'{a}->{b}:{ds}']=r
            lines.append(f"| {a} -> {b} | {ds} | {r['win']} | {r['loss']} | {r['net']:+d} | {r['p_two_sided']:.6g} |")
    lines += ['','## Final query cluster redundancy (322 FP32)','','| Model | Dataset | Queries | Signed offdiag cosine mean | Squared offdiag mean |','|---|---|---:|---:|---:|']
    original=root.parent/'chapter3_frozen_dino_salad_v1/error_diagnosis/summary.json'
    if original.exists():
        source=read(original)
        for arm in ARMS[:3]:
            for ds in ('pitts-test','msls-val'):
                x=source[ds]['models'][arm]['OT']
                lines.append(f"| {arm} (v1 diagnosis) | {ds} | {source[ds]['queries']} | {x['cluster_cosine']['mean']:.8f} | not recorded |")
    for arm in ARMS[3:]:
        for ds in ('pitts-test','msls-val'):
            p=root/arm/(ds+'_cluster_diagnosis.json')
            if p.exists():
                x=read(p);lines.append(f"| {arm} | {ds} | {x['queries']} | {x['cosine_mean']:.8f} | {x['off_diagonal_square_mean']:.8f} |")
    lines += ['','## Scope and interpretation','',
        'A is exactly v1 Anchored-CCF,rho.25; B is2 independent EMA-Res,rho.15. CAR adds20,800 trainable parameters: LayerNorm128,Linear64x64 cluster mixing/GELU,zero Linear128x128,then .15*rms(raw-cluster).detach()*tanh(raw) before per-cluster normalization.',
        'Original learned scalar dustbin,3-iteration Sinkhorn,score,cluster_features and normalized CLS/token_features path are unchanged. No C1, token replacement, token gate or C2 is instantiated. No orthogonal-loss computation during standard inference.',
        'Raw clusters have shape B64x128 during interaction. After normalization, transpose back to B128x64 before flattening, preserving original SALAD descriptor ordering and zero-step identity.',
        'Every microbatch returns both descriptors and per-image orthogonal penalties explicitly through non-reentrant checkpoint. Full128-image retrieval MS is computed once; per-image penalties concatenate then average once before a single joint backward/update. The penalty uses FP32 normalized-cluster Gram and all64*63 offdiagonal squared entries, excludes diagonal, weight.1.',
        'All common initial A/B/SALAD tensors match v1 directly. Both models match original SALAD at step0 FP32. Orthogonal-basis penalty0 and identical-cluster penalty1 unit checks pass; trainable gradients finite and source DINO gradNone for3 updates.',
        'A signed mean cosine .2065 by itself does not establish excessive redundancy or its causal role in errors. This experiment jointly changes the interaction network and the regularizer, so their individual contributions are not isolated. Lower cosine is a mechanism metric, not evidence of improved retrieval on its own.',
        'Public cluster diagnostics use all query images (6816/740), final FP32 weights, and the same channel-major local layout/per-cluster L2 definition as the prior diagnosis. Signed and squared means are different metrics; the regularizer optimizes the latter. Baseline AB signed references are approximately .20647950/.16432115.',
        'Dropout.3 is retained; non-reentrant checkpoint preserves RNG; checkpoints save/restore CPU/CUDA/Python/NumPy RNG. Only final2000 checkpoints are evaluated. No intermediate public weight/seed/EMA selection.',
        'Single-seed exact paired tests are uncorrected for multiple comparisons. Latency is full model FP32 batch1,10 warmups/50 samples on a shared GPU; v1 reference latency is reused.']
    (root/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (root/'paired_results.json').write_text(json.dumps(paired_results,indent=2))
