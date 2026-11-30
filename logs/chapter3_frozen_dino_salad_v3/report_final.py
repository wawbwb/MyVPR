"""Five-row report: three reused references and two fresh C1 arms."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('arm_base','arm_a','arm_ab','arm_c1','arm_v1ab_c1')
DATA=('pitts-val','pitts-test','msls-val')
def read(path):return json.loads(path.read_text())

def build_report(root):
    hits={};results={}
    lines=['# Frozen DINO SALAD v3: C1 standalone and v1 AB+C1','',
        'Only arm_c1 and arm_v1ab_c1 are newly trained. v1 base/A/AB results, query hits and latency are reused without checkpoint copying or training. Frozen original Meta DINOv2-B/14; official SALAD aggregation architecture retrained under user protocol, not a published checkpoint or full paper reproduction.',
        'seed42,2000 live GSV280 steps, exact v1 place/view schedule, pure GPS50m MS,8448-d unit descriptors, final step322 three-set evaluations only. All12 DINO blocks and norm stay frozen/eval/no_grad. No C2, margin loss, anchor loss, hashes or downloads.','']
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
    pairs=[('arm_ab','arm_v1ab_c1'),('arm_base','arm_c1'),('arm_base','arm_v1ab_c1'),('arm_base','arm_a'),('arm_a','arm_ab'),('arm_c1','arm_v1ab_c1')]
    paired_results={}
    for a,b in pairs:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            with np.load(root/a/(ds+'_322.npz')) as x,np.load(root/b/(ds+'_322.npz')) as y:np.testing.assert_array_equal(x['query_ids'],y['query_ids'])
            r=paired(hits[a][ds][:,0],hits[b][ds][:,0]);paired_results[f'{a}->{b}:{ds}']=r
            lines.append(f"| {a} -> {b} | {ds} | {r['win']} | {r['loss']} | {r['net']:+d} | {r['p_two_sided']:.6g} |")
    lines += ['','## Scope and interpretation','',
        'A is unchanged from v1 including rhoA=.25; B is2 independent EMA-Res,rho.15 each. C1 is the unchanged depthwise3x3/GELU/zero1x1 bounded score-input residual,rho.15. Its596,736 parameters affect only SALAD.score input; cluster_features reads the original enhanced patches and token_features reads the unchanged normalized CLS.',
        'Original learned scalar dustbin,3-iteration Sinkhorn and aggregation normalization are unchanged. There is no token replacement, token residual, token gate or C2 module instantiated or registered.',
        'All common initial A/B/SALAD/C1 tensors match v1 directly. Both fresh models match the reference at step0 in FP32; source DINO has no gradients in three-step checks. All new arms start from fresh seed42 head initialization, not trained v1 weights.',
        'The two new arms test C1 standalone and conditional on v1 AB. v2 evidence was conditional on its rhoA=.05 AB; C1 generalization to standalone or rhoA=.25 AB was a hypothesis before this experiment.',
        'Dropout.3 is retained; non-reentrant checkpoint preserves RNG; checkpoints save/restore CPU/CUDA/Python/NumPy RNG. Only final2000 checkpoints are evaluated. No intermediate public weight/seed/EMA selection.',
        'Single-seed exact paired tests are uncorrected for multiple comparisons. Latency is full model FP32 batch1,10 warmups/50 samples on a shared GPU; v1 reference latency is reused.']
    (root/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (root/'paired_results.json').write_text(json.dumps(paired_results,indent=2))
