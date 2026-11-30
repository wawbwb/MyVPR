"""FT2 + Signed-GeM; separate C structure and loss contrasts."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('arm_base','arm_a','arm_ab','arm_abc_struct','arm_abc_full')
DATA=('pitts-val','pitts-test','msls-val')
def read(path):return json.loads(path.read_text())

def build_report(root):
    results={};hits={}
    lines=['# DINOv2 FT2 + Signed-GeM: five-arm single-stage ablation','',
        'All arms: original cached Meta DINOv2-B/14; train blocks[10], blocks[11] and final norm, freeze first10 blocks; seed42, 2000 updates, live GSV280, final weights evaluated at322 only; 768-d L2-normalized descriptors. No teacher/BoQ or anchor loss; no hashes/downloads.','']
    if (root/'backbone_source.json').exists():
        s=read(root/'backbone_source.json')
        lines += [f"Backbone: {s['provenance']}; `{s['path']}`.",f"Feature policy: {s['feature_policy']}.",'']
    if (root/'contract.json').exists():
        c=read(root/'contract.json')
        lines += [f"Common batch: {c['batch_places']} places x4 views = {c['full_batch']} images; microbatch {c['microbatch']}, one shared-batch loss/backward/update.",
            'AdamW: tail blocks/norm lr2e-5 wd1e-4; head lr3e-4 wd1e-3. Both warmup100 then cosine to0 at2000, globalclip1. No persistent feature cache.','']
    lines += ['| Model | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |','|---|---:|---|---|---|---:|']
    for arm in ARMS:
        results[arm]={};hits[arm]={};cells=[]
        complete=root/arm/'complete.json'
        params=f"{read(complete)['parameters']/1e6:.6f}" if complete.exists() else 'pending'
        for ds in DATA:
            p=root/arm/(ds+'_322.json')
            if not p.exists():cells.append('pending');continue
            r=read(p);results[arm][ds]=r
            with np.load(p.with_suffix('.npz')) as z:
                assert z['hits'].sum(0).tolist()==r['counts'];hits[arm][ds]=z['hits'].copy()
            cells.append(f"{r['counts'][0]}/{r['queries']} ({r['recall'][0]:.4f}%)")
        p=root/arm/'latency.json'
        timing=f"{read(p)['ms_mean']:.3f}" if p.exists() else 'pending'
        lines.append(f'| {arm} | {params} | '+' | '.join(cells)+f' | {timing} |')
    lines += ['','## R@1 / R@5 / R@10','','| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |','|---|---|---|---|']
    for arm in ARMS:
        for ds,r in results[arm].items():lines.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(v,4) for v in r['recall'][:3]]} |")
    lines += ['','## Paired query flips','','| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |','|---|---|---:|---:|---:|---:|']
    pairs=list(zip(ARMS[:-1],ARMS[1:]))+[('arm_base',a) for a in ARMS[2:]]
    paired_results={}
    for a,b in pairs:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            with np.load(root/a/(ds+'_322.npz')) as qa,np.load(root/b/(ds+'_322.npz')) as qb:np.testing.assert_array_equal(qa['query_ids'],qb['query_ids'])
            r=paired(hits[a][ds][:,0],hits[b][ds][:,0]);paired_results[f'{a}->{b}:{ds}']=r
            lines.append(f"| {a} -> {b} | {ds} | {r['win']} | {r['loss']} | {r['net']:+d} | {r['p_two_sided']:.6g} |")
    lines += ['','## Attribution and limitations','',
        'AB -> ABC_struct isolates the regional aggregation change under MS loss; ABC_struct -> ABC_full isolates adding the dead-zone margin under identical architecture, initial weights and batches. Every arm trains from original Meta initialization in one stage; no inter-arm weight transfer.',
        'Versus dino_gem_v1, the base changes signed pooling, backbone fine-tuning AND L12 final normalization together. This run cannot separately establish how much each change caused the previous gap. Signed responses may cancel; improvement is a hypothesis, not guaranteed.',
        'Frozen L8/L10 remain raw anchors. Each student owns independent trainable copies of blocks10/11 and norm. The shared frozen Meta source is outside the student; only its first10 blocks are used. Evaluation uses the trained student tail and norm.',
        'A/B are unchanged from v1, rhoA=.25 and each B rho=.15; A receives post-norm L12. A/B start as exact zero residuals. C follows the requested random regional projection/sigmoid formula and is not identity initialized. All common parameters match, and the two C arms have exactly identical complete initial states.',
        'A includes both L12 anchor and cross-layer complement; its total gain does not isolate the cross-layer branch. Each B radius is local, not a global composition bound.',
        'SignedGeM p starts3, forward-clamped[1,6], FP32 signed-power mean and inverse power with magnitude floor1e-6. Regional pooling is2x2 average pooling.',
        'Base/A/AB/ABC_struct use GPS50m-safe MultiSimilarityLoss/Miner only. ABC_full adds .5*mean(ReLU(.10+hardest GPS25m-negative-hardest-positive)); only this additional term has strict zero-gradient dead zone.',
        'No intermediate public checkpoint/seed/EMA selection. Single-seed paired tests are uncorrected for multiple comparisons. FP32 latency is full-model batch1 with10 warmups/50 samples on a shared GPU. Historical directories and cached weights stay read-only.']
    (root/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (root/'paired_results.json').write_text(json.dumps(paired_results,indent=2))
