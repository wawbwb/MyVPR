# Frozen DINO CAR-SALAD: two-arm verification

Only arm_car and arm_v1ab_car are newly trained. v1 base/A/AB results, query hits and latency are reused without checkpoint copying/training. Frozen original Meta DINOv2-B/14; repository official SALAD aggregation architecture under user training protocol, not a published checkpoint or full paper reproduction.
seed42,2000 live GSV280 steps, exact v1 place/view schedule; GPS50m MS+.1*mean(squared offdiagonal normalized-cluster Gram);8448-d unit descriptors, final2000 weights at322 only. All12 DINO blocks and norm frozen/eval/no_grad. No C1/C2, margin/anchor loss, hashes or downloads.

Common batch: 32 places x4 views; microbatch 8; one full-batch loss/backward/update. AdamW3e-4/wd1e-3,warmup100/cosine0,clip1.

| Model | Source | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |
|---|---|---:|---|---|---|---:|
| arm_base | v1 reused | 1.411009 | 7042/7608 (92.5605%) | 6128/6816 (89.9061%) | 639/740 (86.3514%) | 22.962 |
| arm_a | v1 reused | 2.640707 | 7060/7608 (92.7971%) | 6118/6816 (89.7594%) | 633/740 (85.5405%) | 24.102 |
| arm_ab | v1 reused | 3.822083 | 7085/7608 (93.1257%) | 6127/6816 (89.8914%) | 644/740 (87.0270%) | 25.808 |
| arm_car | new | 1.431809 | 7067/7608 (92.8891%) | 6148/6816 (90.1995%) | 623/740 (84.1892%) | 24.111 |
| arm_v1ab_car | new | 3.842883 | 7086/7608 (93.1388%) | 6139/6816 (90.0675%) | 637/740 (86.0811%) | 24.249 |

## R@1/5/10

| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |
|---|---|---|---|
| arm_base | pitts-val | [7042, 7503, 7565] | [92.5605, 98.6199, 99.4348] |
| arm_base | pitts-test | [6128, 6520, 6627] | [89.9061, 95.6573, 97.2271] |
| arm_base | msls-val | [639, 697, 704] | [86.3514, 94.1892, 95.1351] |
| arm_a | pitts-val | [7060, 7517, 7565] | [92.7971, 98.8039, 99.4348] |
| arm_a | pitts-test | [6118, 6524, 6625] | [89.7594, 95.716, 97.1978] |
| arm_a | msls-val | [633, 691, 707] | [85.5405, 93.3784, 95.5405] |
| arm_ab | pitts-val | [7085, 7518, 7568] | [93.1257, 98.817, 99.4742] |
| arm_ab | pitts-test | [6127, 6505, 6619] | [89.8914, 95.4372, 97.1097] |
| arm_ab | msls-val | [644, 693, 705] | [87.027, 93.6486, 95.2703] |
| arm_car | pitts-val | [7067, 7527, 7574] | [92.8891, 98.9353, 99.5531] |
| arm_car | pitts-test | [6148, 6526, 6631] | [90.1995, 95.7453, 97.2858] |
| arm_car | msls-val | [623, 687, 701] | [84.1892, 92.8378, 94.7297] |
| arm_v1ab_car | pitts-val | [7086, 7524, 7573] | [93.1388, 98.8959, 99.54] |
| arm_v1ab_car | pitts-test | [6139, 6527, 6615] | [90.0675, 95.76, 97.0511] |
| arm_v1ab_car | msls-val | [637, 691, 697] | [86.0811, 93.3784, 94.1892] |

## Paired query flips

| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| arm_base -> arm_car | pitts-val | 179 | 154 | +25 | 0.188365 |
| arm_base -> arm_car | pitts-test | 146 | 126 | +20 | 0.249256 |
| arm_base -> arm_car | msls-val | 20 | 36 | -16 | 0.0440465 |
| arm_ab -> arm_v1ab_car | pitts-val | 168 | 167 | +1 | 1 |
| arm_ab -> arm_v1ab_car | pitts-test | 139 | 127 | +12 | 0.500097 |
| arm_ab -> arm_v1ab_car | msls-val | 23 | 30 | -7 | 0.410103 |
| arm_base -> arm_v1ab_car | pitts-val | 192 | 148 | +44 | 0.0195668 |
| arm_base -> arm_v1ab_car | pitts-test | 143 | 132 | +11 | 0.546572 |
| arm_base -> arm_v1ab_car | msls-val | 23 | 25 | -2 | 0.885433 |
| arm_base -> arm_a | pitts-val | 114 | 96 | +18 | 0.240682 |
| arm_base -> arm_a | pitts-test | 70 | 80 | -10 | 0.46255 |
| arm_base -> arm_a | msls-val | 12 | 18 | -6 | 0.361595 |
| arm_a -> arm_ab | pitts-val | 119 | 94 | +25 | 0.0998562 |
| arm_a -> arm_ab | pitts-test | 86 | 77 | +9 | 0.531045 |
| arm_a -> arm_ab | msls-val | 22 | 11 | +11 | 0.0801433 |
| arm_car -> arm_v1ab_car | pitts-val | 110 | 91 | +19 | 0.204105 |
| arm_car -> arm_v1ab_car | pitts-test | 73 | 82 | -9 | 0.520633 |
| arm_car -> arm_v1ab_car | msls-val | 23 | 9 | +14 | 0.0200616 |

## Final query cluster redundancy (322 FP32)

| Model | Dataset | Queries | Signed offdiag cosine mean | Squared offdiag mean |
|---|---|---:|---:|---:|
| arm_base (v1 diagnosis) | pitts-test | 6816 | 0.20632048 | not recorded |
| arm_base (v1 diagnosis) | msls-val | 740 | 0.16622997 | not recorded |
| arm_a (v1 diagnosis) | pitts-test | 6816 | 0.20826308 | not recorded |
| arm_a (v1 diagnosis) | msls-val | 740 | 0.16924512 | not recorded |
| arm_ab (v1 diagnosis) | pitts-test | 6816 | 0.20647950 | not recorded |
| arm_ab (v1 diagnosis) | msls-val | 740 | 0.16432115 | not recorded |
| arm_car | pitts-test | 6816 | 0.13885334 | 0.06577468 |
| arm_car | msls-val | 740 | 0.10824383 | 0.04767954 |
| arm_v1ab_car | pitts-test | 6816 | 0.13639848 | 0.06402690 |
| arm_v1ab_car | msls-val | 740 | 0.10902218 | 0.04741802 |

## Scope and interpretation

A is exactly v1 Anchored-CCF,rho.25; B is2 independent EMA-Res,rho.15. CAR adds20,800 trainable parameters: LayerNorm128,Linear64x64 cluster mixing/GELU,zero Linear128x128,then .15*rms(raw-cluster).detach()*tanh(raw) before per-cluster normalization.
Original learned scalar dustbin,3-iteration Sinkhorn,score,cluster_features and normalized CLS/token_features path are unchanged. No C1, token replacement, token gate or C2 is instantiated. No orthogonal-loss computation during standard inference.
Raw clusters have shape B64x128 during interaction. After normalization, transpose back to B128x64 before flattening, preserving original SALAD descriptor ordering and zero-step identity.
Every microbatch returns both descriptors and per-image orthogonal penalties explicitly through non-reentrant checkpoint. Full128-image retrieval MS is computed once; per-image penalties concatenate then average once before a single joint backward/update. The penalty uses FP32 normalized-cluster Gram and all64*63 offdiagonal squared entries, excludes diagonal, weight.1.
All common initial A/B/SALAD tensors match v1 directly. Both models match original SALAD at step0 FP32. Orthogonal-basis penalty0 and identical-cluster penalty1 unit checks pass; trainable gradients finite and source DINO gradNone for3 updates.
A signed mean cosine .2065 by itself does not establish excessive redundancy or its causal role in errors. This experiment jointly changes the interaction network and the regularizer, so their individual contributions are not isolated. Lower cosine is a mechanism metric, not evidence of improved retrieval on its own.
Public cluster diagnostics use all query images (6816/740), final FP32 weights, and the same channel-major local layout/per-cluster L2 definition as the prior diagnosis. Signed and squared means are different metrics; the regularizer optimizes the latter. Baseline AB signed references are approximately .20647950/.16432115.
Dropout.3 is retained; non-reentrant checkpoint preserves RNG; checkpoints save/restore CPU/CUDA/Python/NumPy RNG. Only final2000 checkpoints are evaluated. No intermediate public weight/seed/EMA selection.
Single-seed exact paired tests are uncorrected for multiple comparisons. Latency is full model FP32 batch1,10 warmups/50 samples on a shared GPU; v1 reference latency is reused.
