# SALAD official-hyperparameter aligned single-arm baseline

Only base_aligned is trained. Historical baseline/BC/SPCLF-F128 directories and weights are read-only. No hashes, extra arms, parameter sweeps, intermediate public evaluation or checkpoint/seed/EMA selection. Only final epoch4 weights are tested on Pitts30k-test/MSLS-val/Nordland-SALAD322FP32. No Pitts-val, AmsterTime or legacy Nordland evaluation.

## Configuration comparison

| Item | Historical salad_base | base_aligned | Official serizba/salad main code |
|---|---|---|---|
| Backbone | Local original Meta DINO-B14,train final4+norm | Same | DINO-B14,train final4+norm |
| SALAD | Repository SALAD,8448d,dropout.3 | Unmodified upstream SALAD snapshot,8448d,dropout.3 | Upstream SALAD,8448d,default dropout.3 |
| Initialization | Seed42 original Meta+random SALAD | Exactly same seeded common tensors; upstream module receives same initial SALAD state | Meta pretrained+new SALAD; main.py no fixed seed |
| Training data |62514places,4epochs,4168updates | Same full coverage |4epochs,60placesx4; count depends local complete dataset |
| drop_last | False | False,final54places/216images | False |
| Resize |224x224,bilinear | Same | Same |
| RandAugment |num_ops3,bilinear; magnitude9,bins31,fillNone defaults | Same | Same defaults |
| Transform order |Resize -> RandAugment -> ToTensor -> ImageNetNormalize | Same | Same |
| ImageNet mean/std |.485/.456/.406;.229/.224/.225 | Same | Same |
| Full batch |60placesx4=240 | Same; last216 | Same with drop_lastFalse |
| Training precision |BF16 micro60 two-pass GradCache | Same (user required) |Direct16-mixed FP16 full batch |
| Dropout RNG |Per-micro full RNG snapshot/restore |Same plus exact pass1/pass2 dropout-mask tests |One direct forward; no replay |
| AdamW lr |6e-5 |6e-5 |6e-5 |
| AdamW weight_decay |1e-4 |9.5e-9 |9.5e-9 |
| Warmup |200updates |None |None active |
| Linear LR |Warmup then decay over remaining3968 to1.2e-5 |torch LinearLR1->.2,total_iters4000,step AFTER optimizer; remaining168updates at1.2e-5 |LinearLR1->.2,total_iters4000,after optimizer |
| Gradient clipping |max_norm1 |None; norm observed only |No gradient_clip_val in Trainer |
| MS |alpha1,beta50,base0,DotProductSimilarity | Same | Same |
| Miner |Cosine MS epsilon.1,customGPS50m mask |Native cosine MSMiner epsilon.1 |Native cosine MSMiner epsilon.1 |
| GPS negative filtering |50m |Completely removed |None |
| Place/view/RandAugment random stream |Stored deterministic city/place schedule and per-place seed rule |Retained to compare with historical run |Per-city pandas dataframe.sample; worker random sampling; reload dataset each epoch |
| Worker count |8 |10 |10 in main.py |
| Checkpoint evaluation |Finalepoch4 only |Finalepoch4 only |main.py validates every epoch and saves top3/last |
| Final tests |322FP32 |322FP32,three requested sets only |Official eval scripts322; training validation224 |

This is a hyperparameter-aligned baseline under the user-required BF16 GradCache and final-only protocol, not a claim of bitwise reproduction of the released checkpoint. The deterministic place/view augmentation stream is retained for comparison and differs from upstream pandas/worker RNG ordering. Multiple optimizer/loss/numerical settings change together, so any score change cannot be attributed uniquely to one hyperparameter.

Official snapshot/source references: https://github.com/serizba/salad/blob/main/main.py ; https://github.com/serizba/salad/blob/main/dataloaders/GSVCitiesDataloader.py ; https://github.com/serizba/salad/blob/main/dataloaders/GSVCitiesDataset.py ; https://github.com/serizba/salad/blob/main/vpr_model.py ; https://github.com/serizba/salad/blob/main/utils/losses.py .

## Numerical implementation alignment

The repository SALAD solver uses scores-typed normalization tensors, whereas upstream constructs float32 normalization/marginal tensors and therefore a different promotion path under BF16. This arm uses upstream models/aggregators/salad.py without edits, with the same initial parameter values and initialization RNG as the historical run. It also returns the upstream normalized output without the extra post-cast L2 normalization used in the historical wrapper. These changes are disclosed as numerical implementation alignment, not hidden additional modules.
GradCache caches deterministic frozen L8 and stochastic tail descriptors in pass1, computes one complete-batch native MS objective, restores each micro CPU/CUDA/Python/NumPy RNG before replay, then restores the post-pass1 global RNG after pass2. The actual shared SALAD dropout outputs zero masks are compared across direct reference/pass1/pass2 in FP32 and BF16 with unequal5+3-image test chunks. Full240-image micro60 smoke updates are discarded before formal initialization.

## Final recall and exact hits

| Model | Dataset | Queries | R@1 | R@5 | R@10 | R@1 net vs old |
|---|---|---:|---|---|---|---:|
| salad_base | pitts-test | 6816 | 6272 (92.0188%) | 6555 (96.1708%) | 6641 (97.4325%) | +0 |
| salad_base | msls-val | 740 | 681 (92.0270%) | 710 (95.9459%) | 713 (96.3514%) | +0 |
| salad_base | nordland-salad | 2760 | 1874 (67.8986%) | 2278 (82.5362%) | 2398 (86.8841%) | +0 |
| base_aligned | pitts-test | 6816 | 6274 (92.0481%) | 6563 (96.2881%) | 6648 (97.5352%) | +2 |
| base_aligned | msls-val | 740 | 678 (91.6216%) | 711 (96.0811%) | 718 (97.0270%) | -3 |
| base_aligned | nordland-salad | 2760 | 1912 (69.2754%) | 2319 (84.0217%) | 2423 (87.7899%) | +38 |
Nordland directly reads the sealed official dbImages/qImages/gt.npy files:27592Winter gallery/2760Summer queries,+/-1frame. The local Winter files reside in datasets/nordland/images/test/queries and Summer files in database; original filename aligned frame IDs are used to map official ordinal queryj to originalframe10*j. No pseudo-UTM GT or27592-query compatibility evaluation is performed.
Previously measured official pretrained release control:2085/2760=75.543478% R@1 using the same mapping/GT. This is a read-only contextual reference, not another training arm; not rerun in this experiment.

## Paired exact McNemar tests

| Dataset | Rank | Repairs | Harms | Net | Two-sided p |
|---|---:|---:|---:|---:|---:|
| pitts-test | 1 | 109 | 107 | +2 | 0.9457736 |
| pitts-test | 5 | 54 | 46 | +8 | 0.4841184 |
| pitts-test | 10 | 36 | 29 | +7 | 0.4570208 |
| msls-val | 1 | 14 | 17 | -3 | 0.7201001 |
| msls-val | 5 | 4 | 3 | +1 | 1 |
| msls-val | 10 | 6 | 1 | +5 | 0.125 |
| nordland-salad | 1 | 236 | 198 | +38 | 0.07560236 |
| nordland-salad | 5 | 148 | 107 | +41 | 0.01209874 |
| nordland-salad | 10 | 117 | 92 | +25 | 0.0966574 |
Single seed; uncorrected paired p values; Nordland sequential-query dependence limits independent-sample significance interpretations.

## Efficiency

| Model | Trainable M | Training min | Peak allocated MiB | FP32 batch1 ms |
|---|---:|---:|---:|---:|
| salad_base | 29.770177 | 88.478 | 5010.154 | 29.0658 |
| base_aligned | 29.770177 | 103.418 | 5010.153 | 25.0365 |
Latency measured on a shared GPU; historical and current measurements are not an isolated hardware speed comparison.

## Current findings

- pitts-test: R@1 net +2, difference +0.0293 percentage points.
- msls-val: R@1 net -3, difference -0.4054 percentage points.
- nordland-salad: R@1 net +38, difference +1.3768 percentage points.

## Completed-run interpretation

The one prescribed arm completed all4168updates/four epochs, followed only by Pitts-test, MSLS-val and official-metadata Nordland322FP32 evaluation. No extra arms or tuning were launched. Final Nordland top20/hit arrays were rechecked directly against the official GT for all2760queries, with exact equality.

R@1 old -> aligned:
- Pitts6272/6816(92.0188%) ->6274/6816(92.0481%):+2,+.02934percentage points,109repairs/107harms,p=.94577.
- MSLS681/740(92.0270%) ->678/740(91.6216%):-3,-.40541points,14/17,p=.72010.
- Nordland1874/2760(67.8986%) ->1912/2760(69.2754%):+38,+1.37681points,236/198,p=.07560.

R@5/R@10 count changes: Pitts+8/+7,MSLS+1/+5,Nordland+41/+25. These are modest improvements in candidate recall, not a decisive recovery of the official pretrained performance. Single-seed/query-wise p values are uncorrected; Nordland frames are correlated.

The independent official-release control was2085/2760=75.54348%. The aligned model remains173hits/6.26812percentage points below it. The old gap was211hits, so this combined alignment closes38/211=18.01% of the original gap. Most of the gap is not resolved by this run. The evidence does not support attributing the original deficit solely to weight_decay,warmup,clipping or GPS filtering. This arm also switched to the exact upstream SALAD numerical path, so even its modest changes cannot be attributed to a unique hyperparameter.

Execution checks:4168finite-loss rows; first lr6e-5; final lr1.2e-5;max observed unscaled gradient norm2.99462 without clipping. Replay descriptor errors at steps1/200/4000/4168 were all0. Both FP32/BF16 direct/pass1/pass2 dropout masks matched exactly in preflight. Thus this run gives no evidence of a missing dropout-replay synchronization bug. Exact replay validates GradCache for its own sampled masks; it does not mean its stochastic masks or arithmetic are bitwise identical to official full240-image FP16 training.

Remaining disclosed deviations/unknowns: required BF16 micro60 GradCache versus upstream directFP16; retained deterministic place/view/RandAugment ordering versus upstream pandas/worker random ordering; fixed seed42/finalepoch4 evaluation versus official main's intermediate validation/top3+last saving. The released checkpoint's exact selected epoch/seed was not established. None of these is proven by this experiment to be the unique cause of the remaining gap.

Efficiency:29.770177M trainable parameters;103.42min training;5010.15MiB peak allocated;FP32 batch1 latency25.04ms on sharedGPU. This is the same model architecture/parameter count as the old baseline; differently timed latency measurements are not evidence of an architectural speed improvement.

The prior SP-CLF result69.3478% and aligned baseline69.2754% are from different training settings; their numerical proximity is not a valid new module ablation. Likewise historical B72.6812% remains a preserved earlier result, not a freshly tested improvement on this aligned baseline. Any future module claims require training-matched controls. This run ends here with all checkpoints/query evidence preserved and no automatic follow-up training.
