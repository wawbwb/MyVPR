# Frozen DINO SALAD v3: C1 standalone and v1 AB+C1

Only arm_c1 and arm_v1ab_c1 are newly trained. v1 base/A/AB results, query hits and latency are reused without checkpoint copying or training. Frozen original Meta DINOv2-B/14; official SALAD aggregation architecture retrained under user protocol, not a published checkpoint or full paper reproduction.
seed42,2000 live GSV280 steps, exact v1 place/view schedule, pure GPS50m MS,8448-d unit descriptors, final step322 three-set evaluations only. All12 DINO blocks and norm stay frozen/eval/no_grad. No C2, margin loss, anchor loss, hashes or downloads.

Common batch: 32 places x4 views; microbatch 8; one full-batch loss/backward/update. AdamW3e-4/wd1e-3,warmup100/cosine0,clip1.

| Model | Source | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |
|---|---|---:|---|---|---|---:|
| arm_base | v1 reused | 1.411009 | 7042/7608 (92.5605%) | 6128/6816 (89.9061%) | 639/740 (86.3514%) | 22.962 |
| arm_a | v1 reused | 2.640707 | 7060/7608 (92.7971%) | 6118/6816 (89.7594%) | 633/740 (85.5405%) | 24.102 |
| arm_ab | v1 reused | 3.822083 | 7085/7608 (93.1257%) | 6127/6816 (89.8914%) | 644/740 (87.0270%) | 25.808 |
| arm_c1 | new | 2.007745 | 7050/7608 (92.6656%) | 6127/6816 (89.8914%) | 637/740 (86.0811%) | 26.445 |
| arm_v1ab_c1 | new | 4.418819 | 7072/7608 (92.9548%) | 6131/6816 (89.9501%) | 633/740 (85.5405%) | 26.188 |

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
| arm_c1 | pitts-val | [7050, 7518, 7575] | [92.6656, 98.817, 99.5662] |
| arm_c1 | pitts-test | [6127, 6522, 6626] | [89.8914, 95.6866, 97.2124] |
| arm_c1 | msls-val | [637, 698, 705] | [86.0811, 94.3243, 95.2703] |
| arm_v1ab_c1 | pitts-val | [7072, 7520, 7576] | [92.9548, 98.8433, 99.5794] |
| arm_v1ab_c1 | pitts-test | [6131, 6537, 6627] | [89.9501, 95.9067, 97.2271] |
| arm_v1ab_c1 | msls-val | [633, 695, 709] | [85.5405, 93.9189, 95.8108] |

## Paired query flips

| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| arm_ab -> arm_v1ab_c1 | pitts-val | 113 | 126 | -13 | 0.437686 |
| arm_ab -> arm_v1ab_c1 | pitts-test | 78 | 74 | +4 | 0.807846 |
| arm_ab -> arm_v1ab_c1 | msls-val | 13 | 24 | -11 | 0.0988717 |
| arm_base -> arm_c1 | pitts-val | 98 | 90 | +8 | 0.6098 |
| arm_base -> arm_c1 | pitts-test | 85 | 86 | -1 | 1 |
| arm_base -> arm_c1 | msls-val | 16 | 18 | -2 | 0.864166 |
| arm_base -> arm_v1ab_c1 | pitts-val | 136 | 106 | +30 | 0.0620714 |
| arm_base -> arm_v1ab_c1 | pitts-test | 93 | 90 | +3 | 0.882518 |
| arm_base -> arm_v1ab_c1 | msls-val | 18 | 24 | -6 | 0.440799 |
| arm_base -> arm_a | pitts-val | 114 | 96 | +18 | 0.240682 |
| arm_base -> arm_a | pitts-test | 70 | 80 | -10 | 0.46255 |
| arm_base -> arm_a | msls-val | 12 | 18 | -6 | 0.361595 |
| arm_a -> arm_ab | pitts-val | 119 | 94 | +25 | 0.0998562 |
| arm_a -> arm_ab | pitts-test | 86 | 77 | +9 | 0.531045 |
| arm_a -> arm_ab | msls-val | 22 | 11 | +11 | 0.0801433 |
| arm_c1 -> arm_v1ab_c1 | pitts-val | 124 | 102 | +22 | 0.162297 |
| arm_c1 -> arm_v1ab_c1 | pitts-test | 92 | 88 | +4 | 0.82314 |
| arm_c1 -> arm_v1ab_c1 | msls-val | 19 | 23 | -4 | 0.643969 |

## Scope and interpretation

A is unchanged from v1 including rhoA=.25; B is2 independent EMA-Res,rho.15 each. C1 is the unchanged depthwise3x3/GELU/zero1x1 bounded score-input residual,rho.15. Its596,736 parameters affect only SALAD.score input; cluster_features reads the original enhanced patches and token_features reads the unchanged normalized CLS.
Original learned scalar dustbin,3-iteration Sinkhorn and aggregation normalization are unchanged. There is no token replacement, token residual, token gate or C2 module instantiated or registered.
All common initial A/B/SALAD/C1 tensors match v1 directly. Both fresh models match the reference at step0 in FP32; source DINO has no gradients in three-step checks. All new arms start from fresh seed42 head initialization, not trained v1 weights.
The two new arms test C1 standalone and conditional on v1 AB. v2 evidence was conditional on its rhoA=.05 AB; C1 generalization to standalone or rhoA=.25 AB was a hypothesis before this experiment.
Dropout.3 is retained; non-reentrant checkpoint preserves RNG; checkpoints save/restore CPU/CUDA/Python/NumPy RNG. Only final2000 checkpoints are evaluated. No intermediate public weight/seed/EMA selection.
Single-seed exact paired tests are uncorrected for multiple comparisons. Latency is full model FP32 batch1,10 warmups/50 samples on a shared GPU; v1 reference latency is reused.
