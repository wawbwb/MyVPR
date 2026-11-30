"""Frozen DINO + SALAD: A/B residuals and structural CA-SALAD attribution."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=('arm_base','arm_a','arm_ab','arm_abc')
DATA=('pitts-val','pitts-test','msls-val')
def read(path):return json.loads(path.read_text())

def build_report(root):
    results={};hits={}
    lines=['# Fully frozen DINOv2 + SALAD: four-arm structural ablation','',
        'Baseline uses the unmodified repository SALAD architecture (CVPR2024), retrained under the user frozen-DINO/2000-step protocol. This does not reproduce the original paper checkpoint or its full training protocol.',
        'All arms: original cached Meta DINOv2-B/14, all12 blocks and final norm frozen/eval/no_grad; seed42, 2000 live GSV280 updates, final weights evaluated at322 only; 8448-d L2-normalized descriptors. All arms use MS only, no margin or anchor loss, no hashes/downloads.','']
    if (root/'backbone_source.json').exists():
        s=read(root/'backbone_source.json')
        lines += [f"Backbone: {s['provenance']}; `{s['path']}`.",f"Feature policy: {s['feature_policy']}.",'']
    if (root/'contract.json').exists():
        c=read(root/'contract.json')
        lines += [f"Common batch: {c['batch_places']} places x4 views = {c['full_batch']} images; microbatch {c['microbatch']}, one shared-batch loss/backward/update.",
            'AdamW: all trainable A/B/C/SALAD lr3e-4 wd1e-3; warmup100 then cosine to0 at2000, globalclip1. No persistent feature cache.','']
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
        'Base -> A -> AB -> ABC tests structural additions under the identical pure MS loss, schedules and common initial parameters. C jointly changes score-input context and global token fusion; this matrix cannot separately isolate its two subcomponents. Every arm starts fresh; no inter-arm trained weight transfer.',
        'Directly uses src.models.aggregators.salad.SALAD(num_channels=768,num_clusters=64,cluster_dim=128,token_dim=256,dropout=.3). Base/A/AB pass the unchanged post-norm CLS; ABC fuses it with the enhanced spatial mean. Sinkhorn and output normalization follow the original formula. SALAD is randomly initialized and trained, rather than loaded from a published checkpoint.',
        'Frozen L8/L10 remain raw anchors; L12 and CLS use the frozen official final norm. All12 blocks and norm stay outside the trainable model and execute under no_grad/eval. No copied tail, trainable norm or backbone parameters exist in the optimizer.',
        'A/B preserve prior structures, rhoA=.25 and each B rho=.15. A/B are zero-residual initialized, and base/A/AB match at step0 in eval. C score-context is zero residual initially, but its randomly initialized token gate mixes CLS and spatial mean, so ABC is not an identity initializer. All shared A/B/SALAD weights match initially.',
        'A includes both L12 anchor and cross-layer complement; its total gain does not isolate the cross-layer branch. Each B radius is local, not a global composition bound.',
        'SALAD dropout stays at official .3 in training and is disabled in eval. Non-reentrant checkpoint preserves dropout RNG; checkpoints restore CPU/CUDA/Python/NumPy RNG on resume. All arms share common initial RNG and identical image schedules.',
        'All four arms use GPS50m-safe MultiSimilarityLoss/Miner only. No margin loss, distillation, anchor or phase switching. Residual diagnostics c.score_context measure bounded score-input changes; c measures fused-token change relative to original CLS, not an additional spatial residual bound.',
        'CA-SALAD adds DWConv3x3(768groups,biasFalse), GELU, zero Conv1x1(768->768,biasFalse), then rho.15 RMS-tanh only before SALAD.score. cluster_features still reads unmodified X_out. Its original learned scalar dustbin is unchanged; context may indirectly affect dustbin assignments through Sinkhorn, but this is not a new patch-dependent dustbin head.',
        'CA token fusion uses sigmoid Linear1536->768 on [post-norm CLS,mean(X_out)] and a convex mixture before the original token_features. Output normalization, cluster aggregation and log_optimal_transport(iterations3) follow the original SALAD formula. The copied formula is checked numerically against original SALAD when score residual is zero and both token inputs coincide.',
        'Previous results showed limited gains with FT2 but did not directly establish gradient conflict as a cause. This experiment tests a fully frozen alternative; it does not by itself establish prior gradient competition.',
        'No intermediate public checkpoint/seed/EMA selection. Single-seed paired tests are uncorrected for multiple comparisons. FP32 latency is full-model batch1 with10 warmups/50 samples on a shared GPU. Historical directories and cached weights stay read-only.']
    (root/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (root/'paired_results.json').write_text(json.dumps(paired_results,indent=2))
