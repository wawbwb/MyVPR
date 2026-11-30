"""Single-arm official-hyperparameter alignment report and paired query tests."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
SETS=('pitts-test','msls-val','nordland-salad')
def read(p):return json.loads(p.read_text())
def build_report(root):
    lines=['# SALAD official-hyperparameter aligned single-arm baseline','',
        'Only base_aligned is trained. Historical baseline/BC/SPCLF-F128 directories and weights are read-only. No hashes, extra arms, parameter sweeps, intermediate public evaluation or checkpoint/seed/EMA selection. Only final epoch4 weights are tested on Pitts30k-test/MSLS-val/Nordland-SALAD322FP32. No Pitts-val, AmsterTime or legacy Nordland evaluation.','',
        '## Configuration comparison','',
        '| Item | Historical salad_base | base_aligned | Official serizba/salad main code |',
        '|---|---|---|---|',
        '| Backbone | Local original Meta DINO-B14,train final4+norm | Same | DINO-B14,train final4+norm |',
        '| SALAD | Repository SALAD,8448d,dropout.3 | Unmodified upstream SALAD snapshot,8448d,dropout.3 | Upstream SALAD,8448d,default dropout.3 |',
        '| Initialization | Seed42 original Meta+random SALAD | Exactly same seeded common tensors; upstream module receives same initial SALAD state | Meta pretrained+new SALAD; main.py no fixed seed |',
        '| Training data |62514places,4epochs,4168updates | Same full coverage |4epochs,60placesx4; count depends local complete dataset |',
        '| drop_last | False | False,final54places/216images | False |',
        '| Resize |224x224,bilinear | Same | Same |',
        '| RandAugment |num_ops3,bilinear; magnitude9,bins31,fillNone defaults | Same | Same defaults |',
        '| Transform order |Resize -> RandAugment -> ToTensor -> ImageNetNormalize | Same | Same |',
        '| ImageNet mean/std |.485/.456/.406;.229/.224/.225 | Same | Same |',
        '| Full batch |60placesx4=240 | Same; last216 | Same with drop_lastFalse |',
        '| Training precision |BF16 micro60 two-pass GradCache | Same (user required) |Direct16-mixed FP16 full batch |',
        '| Dropout RNG |Per-micro full RNG snapshot/restore |Same plus exact pass1/pass2 dropout-mask tests |One direct forward; no replay |',
        '| AdamW lr |6e-5 |6e-5 |6e-5 |',
        '| AdamW weight_decay |1e-4 |9.5e-9 |9.5e-9 |',
        '| Warmup |200updates |None |None active |',
        '| Linear LR |Warmup then decay over remaining3968 to1.2e-5 |torch LinearLR1->.2,total_iters4000,step AFTER optimizer; remaining168updates at1.2e-5 |LinearLR1->.2,total_iters4000,after optimizer |',
        '| Gradient clipping |max_norm1 |None; norm observed only |No gradient_clip_val in Trainer |',
        '| MS |alpha1,beta50,base0,DotProductSimilarity | Same | Same |',
        '| Miner |Cosine MS epsilon.1,customGPS50m mask |Native cosine MSMiner epsilon.1 |Native cosine MSMiner epsilon.1 |',
        '| GPS negative filtering |50m |Completely removed |None |',
        '| Place/view/RandAugment random stream |Stored deterministic city/place schedule and per-place seed rule |Retained to compare with historical run |Per-city pandas dataframe.sample; worker random sampling; reload dataset each epoch |',
        '| Worker count |8 |10 |10 in main.py |',
        '| Checkpoint evaluation |Finalepoch4 only |Finalepoch4 only |main.py validates every epoch and saves top3/last |',
        '| Final tests |322FP32 |322FP32,three requested sets only |Official eval scripts322; training validation224 |','',
        'This is a hyperparameter-aligned baseline under the user-required BF16 GradCache and final-only protocol, not a claim of bitwise reproduction of the released checkpoint. The deterministic place/view augmentation stream is retained for comparison and differs from upstream pandas/worker RNG ordering. Multiple optimizer/loss/numerical settings change together, so any score change cannot be attributed uniquely to one hyperparameter.','',
        'Official snapshot/source references: https://github.com/serizba/salad/blob/main/main.py ; https://github.com/serizba/salad/blob/main/dataloaders/GSVCitiesDataloader.py ; https://github.com/serizba/salad/blob/main/dataloaders/GSVCitiesDataset.py ; https://github.com/serizba/salad/blob/main/vpr_model.py ; https://github.com/serizba/salad/blob/main/utils/losses.py .','',
        '## Numerical implementation alignment','',
        'The repository SALAD solver uses scores-typed normalization tensors, whereas upstream constructs float32 normalization/marginal tensors and therefore a different promotion path under BF16. This arm uses upstream models/aggregators/salad.py without edits, with the same initial parameter values and initialization RNG as the historical run. It also returns the upstream normalized output without the extra post-cast L2 normalization used in the historical wrapper. These changes are disclosed as numerical implementation alignment, not hidden additional modules.',
        'GradCache caches deterministic frozen L8 and stochastic tail descriptors in pass1, computes one complete-batch native MS objective, restores each micro CPU/CUDA/Python/NumPy RNG before replay, then restores the post-pass1 global RNG after pass2. The actual shared SALAD dropout outputs zero masks are compared across direct reference/pass1/pass2 in FP32 and BF16 with unequal5+3-image test chunks. Full240-image micro60 smoke updates are discarded before formal initialization.','',
        '## Final recall and exact hits','','| Model | Dataset | Queries | R@1 | R@5 | R@10 | R@1 net vs old |','|---|---|---:|---|---|---|---:|']
    results={};hits={};ids={}
    for arm in ('salad_base','base_aligned'):
        results[arm]={};hits[arm]={};ids[arm]={}
        for name in SETS:
            p=root/arm/(name+'_322.json')
            if not p.exists():lines.append(f'| {arm} | {name} | pending | pending | pending | pending | pending |');continue
            r=read(p);results[arm][name]=r
            with np.load(p.with_suffix('.npz')) as z:hits[arm][name]=z['hits'].copy();ids[arm][name]=z['query_ids'].copy()
            assert hits[arm][name].sum(0).tolist()==r['counts']
            delta=r['counts'][0]-results['salad_base'][name]['counts'][0]
            cells=[f'{n} ({v:.4f}%)' for n,v in zip(r['counts'][:3],r['recall'][:3])]
            lines.append(f"| {arm} | {name} | {r['queries']} | "+' | '.join(cells)+f' | {delta:+d} |')
    lines+=['Nordland directly reads the sealed official dbImages/qImages/gt.npy files:27592Winter gallery/2760Summer queries,+/-1frame. The local Winter files reside in datasets/nordland/images/test/queries and Summer files in database; original filename aligned frame IDs are used to map official ordinal queryj to originalframe10*j. No pseudo-UTM GT or27592-query compatibility evaluation is performed.',
        'Previously measured official pretrained release control:2085/2760=75.543478% R@1 using the same mapping/GT. This is a read-only contextual reference, not another training arm; not rerun in this experiment.','',
        '## Paired exact McNemar tests','','| Dataset | Rank | Repairs | Harms | Net | Two-sided p |','|---|---:|---:|---:|---:|---:|']
    tests={}
    for name in SETS:
        if name not in hits['base_aligned']:continue
        np.testing.assert_array_equal(ids['salad_base'][name],ids['base_aligned'][name])
        for col,rank in enumerate((1,5,10)):
            p=paired(hits['salad_base'][name][:,col],hits['base_aligned'][name][:,col]);tests[f'{name}:R{rank}']=p
            lines.append(f"| {name} | {rank} | {p['win']} | {p['loss']} | {p['net']:+d} | {p['p_two_sided']:.7g} |")
    lines+=['Single seed; uncorrected paired p values; Nordland sequential-query dependence limits independent-sample significance interpretations.','',
        '## Efficiency','','| Model | Trainable M | Training min | Peak allocated MiB | FP32 batch1 ms |','|---|---:|---:|---:|---:|']
    for arm in ('salad_base','base_aligned'):
        cp=root/arm/'complete.json';lp=root/arm/'latency.json';c=read(cp) if cp.exists() else None;l=read(lp) if lp.exists() else None
        cells=[f"{c['trainable_parameters']/1e6:.6f}" if c else 'pending',f"{c['training_seconds']/60:.3f}" if c else 'pending',f"{c['peak_allocated_MiB']:.3f}" if c else 'pending',f"{l['ms_mean']:.4f}" if l else 'pending']
        lines.append(f'| {arm} | '+' | '.join(cells)+' |')
    lines+=['Latency measured on a shared GPU; historical and current measurements are not an isolated hardware speed comparison.','', '## Current findings','']
    for name in SETS:
        if name in results['base_aligned']:
            old=results['salad_base'][name];new=results['base_aligned'][name]
            lines.append(f"- {name}: R@1 net {new['counts'][0]-old['counts'][0]:+d}, difference {new['recall'][0]-old['recall'][0]:+.4f} percentage points.")
    (root/'final_report.md').write_text('\n'.join(lines)+'\n');(root/'paired_results.json').write_text(json.dumps(tests,indent=2))
