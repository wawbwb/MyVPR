# Aligned SALAD five-arm single-factor verification

Baseline: read-only chapter3_salad_official_aligned_v1/base_aligned final weights and results. Every new arm starts independently from the identical seed42 original Meta DINO/SALAD initial tensors, not from the trained baseline or preceding arm. The two phases are experiment ordering, not sequential model fine-tuning.
Locked base protocol:62514places,4epochs/4168updates,60placesx4images,last54places/drop_lastFalse;224bilinear Resize+RandAugment3;BF16 micro60 two-pass GradCache. Frozen DINO blocks0-7,train8-11+norm. Same upstream SALAD float32 Sinkhorn path and no post-cast L2 renormalization. AdamW6e-5/wd9.5e-9;no warmup/no clipping;LinearLR1->.2,total_iters4000 after optimizer,then168updates at1.2e-5. Native MS alpha1/beta50/base0 and cosine miner epsilon.1,no GPS mask. Identical stored aligned place/view/augmentation schedule and restored CPU/CUDA/Python/NumPy RNG per micro.
Only final epoch4 weights are evaluated on322FP32 Pitts-test/MSLS-val/Nordland-SALAD; primary Nordland directly uses official27592DB/2760query lists and GT,+/-1frame,verified Winter DB/Summer queries mapping. No Pitts-val/AmsterTime/legacy Nordland,hashes,extra arms,automatic tuning,checkpoint/seed/EMA selection.
A: frozen indices5/7 extra BF16 caches (main boundary tensor preserved),independent LN,concat1536->128/GELU/128->768,default nonzero initialization,gamma initialized.10 (explicit user approval; original request.05 measured.589% residual). B: original independent EMA768/G32/rho.15 x2/x1 only cluster_features routing;score sees clean spatial features and token sees original final CLS. C1: global/local zero last heads,FP32 z=dust_bin+2*tanh(global+local),upstream Sinkhorn. C2: same baseline architecture,MS+.05*||normalized score-row Gram-I||F^2/64,exactly one separate parameter regularizer backward per full batch AFTER all pass2 micros.

## Recall and exact hits

| Model | Dataset | Queries | R@1 | R@5 | R@10 | Net R@1 vs base_aligned |
|---|---|---:|---|---|---|---:|
| base_aligned | pitts-test | 6816 | 6274 (92.0481%) | 6563 (96.2881%) | 6648 (97.5352%) | +0 |
| base_aligned | msls-val | 740 | 678 (91.6216%) | 711 (96.0811%) | 718 (97.0270%) | +0 |
| base_aligned | nordland-salad | 2760 | 1912 (69.2754%) | 2319 (84.0217%) | 2423 (87.7899%) | +0 |
| arm_a_cbclf | pitts-test | pending | pending | pending | pending | pending |
| arm_a_cbclf | msls-val | pending | pending | pending | pending | pending |
| arm_a_cbclf | nordland-salad | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x2 | pitts-test | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x2 | msls-val | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x2 | nordland-salad | pending | pending | pending | pending | pending |
| arm_c1_adaptive_dustbin | pitts-test | pending | pending | pending | pending | pending |
| arm_c1_adaptive_dustbin | msls-val | pending | pending | pending | pending | pending |
| arm_c1_adaptive_dustbin | nordland-salad | pending | pending | pending | pending | pending |
| arm_c2_cproto | pitts-test | pending | pending | pending | pending | pending |
| arm_c2_cproto | msls-val | pending | pending | pending | pending | pending |
| arm_c2_cproto | nordland-salad | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x1 | pitts-test | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x1 | msls-val | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x1 | nordland-salad | pending | pending | pending | pending | pending |

## Paired exact McNemar tests

| Reference -> candidate | Dataset | Rank | Repairs | Harms | Net | Two-sided p |
|---|---|---:|---:|---:|---:|---:|
Single seed,uncorrected multiple paired tests;Nordland frames correlated. Report effect sizes and query counts alongside p values.

## Query-only residual and cluster diagnostics

| Model | Dataset | A residual mean | B0 residual mean | B1 residual mean | Cluster offdiag cosine | Cluster offdiag square |
|---|---|---:|---:|---:|---:|---:|
| base_aligned | pitts-test | n/a | n/a | n/a | 0.15837059 | 0.09315315 |
| base_aligned | msls-val | n/a | n/a | n/a | 0.12058588 | 0.069592505 |
| base_aligned | nordland-salad | n/a | n/a | n/a | 0.17668986 | 0.10377057 |

## Learned parameter diagnostics

| Model | gamma mean | gamma std | gamma max abs | dust_bin | Score prototype offdiag squared mean | Ortho loss |
|---|---:|---:|---:|---:|---:|---:|
| base_aligned | n/a | n/a | n/a | 1.0067202 | 0.0088480227 | 0.55742538 |

## Dynamic dustbin diagnostics (query images only)

| Model | Dataset | Effective z mean | Across-image mean std | Mean within-image spatial std | Combined z std | Mean dustbin absorption probability | Mean total dustbin mass |
|---|---|---:|---:|---:|---:|---:|---:|
| base_aligned | pitts-test | 1.0067201 | 0 | 0 | 0.00050936365 | 0.8832772 | 467.25363 |
| base_aligned | msls-val | 1.0067201 | 0 | 0 | 0.00050936365 | 0.88470375 | 468.00827 |
| base_aligned | nordland-salad | 1.0067201 | 0 | 0 | 0.00050936365 | 0.88292312 | 467.06632 |
Sinkhorn row marginals constrain total dustbin mass. Dynamic spatial redistribution and retrieval performance must be examined jointly; a mean dustbin probability alone does not demonstrate freely increased/decreased rejection.

## Efficiency

| Model | Trainable M | Added parameters | Training min | Peak allocated MiB | FP32 batch1 ms |
|---|---:|---:|---:|---:|---:|
| base_aligned | 29.770177 | 0 | 103.418 | 5010.153 | 25.0365 |
| arm_a_cbclf | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x2 | pending | pending | pending | pending | pending |
| arm_c1_adaptive_dustbin | pending | pending | pending | pending | pending |
| arm_c2_cproto | pending | pending | pending | pending | pending |
| arm_b_ema768_decoupled_x1 | pending | pending | pending | pending | pending |
Historical baseline efficiency is reused read-only. Shared-GPU latency can fluctuate; C2 has identical inference operations to baseline, so measured timing differences are not an architectural acceleration.

## Current R@1 findings

