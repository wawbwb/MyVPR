import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('arm_base','arm_a','arm_ab','arm_abc')
DATA=('pitts-val','pitts-test','msls-val')
def read(p):return json.loads(p.read_text())
def build_report(root):
    rows=['# ResNet50 + MixVPR, incremental ablation','',
        'Official repository architecture, ImageNet1K V1 local weights; fresh training under the requested protocol. These are not published checkpoint scores. No downloads or hashes. All arms seed42, 3000 single-stage updates, 320 training and final-only 320 evaluation, 4096-d unit descriptors.',
        'Frozen stem/layer1/layer2 eval/no_grad; layer3 trainable, including BN affine and running statistics. Training microbatches use their own BN statistics; recomputation restores running buffers to prevent duplicate updates. Effective full batch jointly computes one GPS50m MS loss and one backward/update.',
        'A: multiscale anchored pyramid, radius .25. B: two independent EMA-Res, radius .15. C: slot-mean-conditioned additive channel residual, radius .15, after row_proj, plus .05 off-diagonal squared slot Gram regularizer. Slot normalization is only for the regularizer; official flatten/L2 output preserved.','']
    if (root/'contract.json').exists():
        c=read(root/'contract.json');rows += [f"Batch {c['batch_places']} places x4; microbatch {c['microbatch']}. AdamW layer3 1e-4/wd1e-4, heads3e-4/wd1e-3; warmup150/cosine0; clip1. Precision {c['precision']}.",'']
    rows+=['| Model | Trainable M | Pitts-val R@1 | Pitts-test R@1 | MSLS R@1 | FP32 ms |','|---|---:|---|---|---|---:|']
    results={};hits={}
    for arm in ARMS:
        results[arm]={};hits[arm]={};cells=[]
        p=root/arm/'complete.json';params=f"{read(p)['parameters']/1e6:.6f}" if p.exists() else 'pending'
        for ds in DATA:
            p=root/arm/(ds+'_320.json')
            if not p.exists():cells.append('pending');continue
            r=read(p);results[arm][ds]=r
            with np.load(p.with_suffix('.npz')) as z:hits[arm][ds]=z['hits'].copy()
            assert hits[arm][ds].sum(0).tolist()==r['counts']
            cells.append(f"{r['counts'][0]}/{r['queries']} ({r['recall'][0]:.4f}%)")
        p=root/arm/'latency.json';lat=f"{read(p)['ms_mean']:.3f}" if p.exists() else 'pending'
        rows.append(f'| {arm} | {params} | '+' | '.join(cells)+f' | {lat} |')
    rows+=['','| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |','|---|---|---|---|']
    for arm in ARMS:
        for ds,r in results[arm].items():rows.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(x,4) for x in r['recall'][:3]]} |")
    rows+=['','| Comparison | Dataset | Rank | Wins | Losses | Net | Exact paired p |','|---|---|---:|---:|---:|---:|---:|']
    paired_results={}
    for a,b in [('arm_base','arm_a'),('arm_a','arm_ab'),('arm_ab','arm_abc'),('arm_base','arm_ab'),('arm_base','arm_abc')]:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            with np.load(root/a/(ds+'_320.npz')) as x,np.load(root/b/(ds+'_320.npz')) as y:np.testing.assert_array_equal(x['query_ids'],y['query_ids'])
            for i,rank in enumerate((1,5,10)):
                p=paired(hits[a][ds][:,i],hits[b][ds][:,i]);paired_results[f'{a}->{b}:{ds}:R{rank}']=p
                rows.append(f"| {a} -> {b} | {ds} | {rank} | {p['win']} | {p['loss']} | {p['net']:+d} | {p['p_two_sided']:.6g} |")
    rows+=['','Single seed; paired p values are uncorrected. Shared GPU latency can reflect contention. C network and regularizer are jointly added, so AB->ABC does not independently identify their effects. No intermediate checkpoint selection. Historical directories remain read-only.']
    (root/'final_report.md').write_text('\n'.join(rows)+'\n')
    (root/'paired_results.json').write_text(json.dumps(paired_results,indent=2))
