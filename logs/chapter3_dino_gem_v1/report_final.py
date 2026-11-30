"""Summarize trained GeM baseline and incremental 768-dimensional arms."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired

ARMS=('arm_base','arm_a','arm_ab','arm_abc')
DATA=('pitts-val','pitts-test','msls-val')
def read(path):return json.loads(path.read_text())

def build_report(root):
    results={};hits={}
    lines=['# Frozen DINOv2 + GeM: single-stage incremental ablation','',
        'All four arms: seed 42, 2000 updates, live GSV images at 280; final step only, three public sets at 322; 768-d L2-normalized descriptors. No BoQ pooling or BoQ teacher; no anchor loss; no hashes or network downloads.','']
    if (root/'backbone_source.json').exists():
        source=read(root/'backbone_source.json')
        lines += [f"Backbone: {source['provenance']}; `{source['path']}`.",f"Feature policy: {source['feature_policy']}.",'']
    if (root/'contract.json').exists():
        c=read(root/'contract.json')
        lines += [f"Common batch: {c['batch_places']} places x 4 views = {c['full_batch']} images; microbatch {c['microbatch']}, one shared-batch metric loss/backward/update. Frozen features are not cached between steps.",'']
    lines += ['| Model | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |',
              '|---|---:|---|---|---|---:|']
    for arm in ARMS:
        results[arm]={};hits[arm]={};cells=[]
        complete=root/arm/'complete.json'
        params=f"{read(complete)['parameters']/1e6:.6f}" if complete.exists() else 'pending'
        for ds in DATA:
            path=root/arm/(ds+'_322.json')
            if not path.exists():cells.append('pending');continue
            r=read(path);results[arm][ds]=r
            with np.load(path.with_suffix('.npz')) as z:
                assert z['hits'].sum(0).tolist()==r['counts']
                hits[arm][ds]=z['hits'].copy()
            cells.append(f"{r['counts'][0]}/{r['queries']} ({r['recall'][0]:.4f}%)")
        p=root/arm/'latency.json'
        timing=f"{read(p)['ms_mean']:.3f}" if p.exists() else 'pending'
        lines.append(f'| {arm} | {params} | '+ ' | '.join(cells)+f' | {timing} |')
    lines += ['','## R@1 / R@5 / R@10','','| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |',
              '|---|---|---|---|']
    for arm in ARMS:
        for ds,r in results[arm].items():
            lines.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(v,4) for v in r['recall'][:3]]} |")
    lines += ['','## Paired query flips','','| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |',
              '|---|---|---:|---:|---:|---:|']
    pairs=list(zip(ARMS[:-1],ARMS[1:]))+[('arm_base','arm_ab'),('arm_base','arm_abc')]
    paired_results={}
    for a,b in pairs:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            qa=np.load(root/a/(ds+'_322.npz'))['query_ids'];qb=np.load(root/b/(ds+'_322.npz'))['query_ids']
            np.testing.assert_array_equal(qa,qb)
            r=paired(hits[a][ds][:,0],hits[b][ds][:,0]);paired_results[f'{a}->{b}:{ds}']=r
            lines.append(f"| {a} -> {b} | {ds} | {r['win']} | {r['loss']} | {r['net']:+d} | {r['p_two_sided']:.6g} |")
    lines += ['','## Interpretation and scope','',
        'The comparison base -> A -> AB isolates structural additions A and B. AB -> ABC measures the combined C intervention (regional pooling AND the margin loss); it does not isolate those two contributions.',
        'A and each B block start as exact zero residuals. The specified C region projection and sigmoid mixture change the initial readout; no claim of C identity initialization is made. Shared A/B/GeM/LN/Linear parameters have identical initialization across arms.',
        'This is an independently trained 768-d GeM baseline, not the previous 12288-d BoQ baseline. Dimension and descriptor storage decrease 16-fold; this does not imply a 16-fold latency improvement.',
        'p-values are single-seed exact paired tests without multiple-comparison correction. Latency includes backbone and full head in FP32, batch 1, 10 warmups and 50 timed forwards; shared GPU contention may affect timings. No EMA, intermediate public checkpoints or seed selection.',
        'Frozen DINO stays eval/no_grad, including all 12 blocks. Raw block 8/10/12 features are retained to match the verified Anchored-CCF input convention. GeM clamps features at 1e-6 and computes powers in FP32; the 2x2 region path uses average pooling exactly as specified.',
        'A uses the full 1,229,698-parameter CleanCRG equivalent of the complete AnchoredConditionalNeck, with last-layer-only anchor plus the two cross-layer conditional branches; rho A=.25. B has two independently initialized 768-channel EMA-Res blocks (32 groups, 24 channels/group), each rho=.15.',
        'A residual radius and each B residual radius are local bounds, not a single global bound on the composition. Baseline/A/AB use GPS-50m-filtered MultiSimilarity alone. ABC adds .5 * mean(ReLU(.10 + hardest GPS-25m-negative - hardest-positive)); only that additional term has a strict zero-gradient dead zone.']
    (root/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (root/'paired_results.json').write_text(json.dumps(paired_results,indent=2))
