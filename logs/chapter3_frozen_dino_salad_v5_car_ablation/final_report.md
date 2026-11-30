# Frozen DINO CAR attribution v5

New training: arm_v1ab_ci (CI,pure MS),arm_v1ab_ortho002 (no CI,MS+.02 ortho). Reuse v1base/AB,v4AB+CAR(.1) metrics/hits/latency only;no weights copied or retrained. Original Meta DINO12blocks+norm frozen/eval/no_grad;official SALAD architecture under user protocol,not full paper/checkpoint reproduction.
seed42,2000 liveGSV280 updates,exactv1 schedule,8448-d unit descriptors,final2000 weights322 three-set evaluation only. No C1/C2,margin/anchor loss,hashes/downloads.

Batch 32 places x4 views,microbatch8,one full-batch loss/backward/update. AdamW3e-4/wd1e-3,warmup100/cosine0,clip1.

| Model | Source | Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |
|---|---|---:|---|---|---|---:|
| arm_base | v1 reused | 1.411009 | 7042/7608 (92.5605%) | 6128/6816 (89.9061%) | 639/740 (86.3514%) | 22.962 |
| arm_ab | v1 reused | 3.822083 | 7085/7608 (93.1257%) | 6127/6816 (89.8914%) | 644/740 (87.0270%) | 25.808 |
| arm_v4ab_car | v4 reused | 3.842883 | 7086/7608 (93.1388%) | 6139/6816 (90.0675%) | 637/740 (86.0811%) | 24.249 |
| arm_v1ab_ci | new | 3.842883 | 7050/7608 (92.6656%) | 6128/6816 (89.9061%) | 630/740 (85.1351%) | 34.246 |
| arm_v1ab_ortho002 | new | 3.822083 | 7061/7608 (92.8102%) | 6166/6816 (90.4636%) | 633/740 (85.5405%) | 38.188 |

## R@1/5/10

| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |
|---|---|---|---|
| arm_base | pitts-val | [7042, 7503, 7565] | [92.5605, 98.6199, 99.4348] |
| arm_base | pitts-test | [6128, 6520, 6627] | [89.9061, 95.6573, 97.2271] |
| arm_base | msls-val | [639, 697, 704] | [86.3514, 94.1892, 95.1351] |
| arm_ab | pitts-val | [7085, 7518, 7568] | [93.1257, 98.817, 99.4742] |
| arm_ab | pitts-test | [6127, 6505, 6619] | [89.8914, 95.4372, 97.1097] |
| arm_ab | msls-val | [644, 693, 705] | [87.027, 93.6486, 95.2703] |
| arm_v4ab_car | pitts-val | [7086, 7524, 7573] | [93.1388, 98.8959, 99.54] |
| arm_v4ab_car | pitts-test | [6139, 6527, 6615] | [90.0675, 95.76, 97.0511] |
| arm_v4ab_car | msls-val | [637, 691, 697] | [86.0811, 93.3784, 94.1892] |
| arm_v1ab_ci | pitts-val | [7050, 7516, 7570] | [92.6656, 98.7907, 99.5005] |
| arm_v1ab_ci | pitts-test | [6128, 6516, 6626] | [89.9061, 95.5986, 97.2124] |
| arm_v1ab_ci | msls-val | [630, 693, 704] | [85.1351, 93.6486, 95.1351] |
| arm_v1ab_ortho002 | pitts-val | [7061, 7524, 7571] | [92.8102, 98.8959, 99.5137] |
| arm_v1ab_ortho002 | pitts-test | [6166, 6555, 6661] | [90.4636, 96.1708, 97.7259] |
| arm_v1ab_ortho002 | msls-val | [633, 694, 707] | [85.5405, 93.7838, 95.5405] |

## Paired query flips

| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| arm_base -> arm_v4ab_car | pitts-val | 192 | 148 | +44 | 0.0195668 |
| arm_base -> arm_v4ab_car | pitts-test | 143 | 132 | +11 | 0.546572 |
| arm_base -> arm_v4ab_car | msls-val | 23 | 25 | -2 | 0.885433 |
| arm_base -> arm_v1ab_ci | pitts-val | 119 | 111 | +8 | 0.644488 |
| arm_base -> arm_v1ab_ci | pitts-test | 83 | 83 | +0 | 1 |
| arm_base -> arm_v1ab_ci | msls-val | 12 | 21 | -9 | 0.162756 |
| arm_base -> arm_v1ab_ortho002 | pitts-val | 151 | 132 | +19 | 0.284604 |
| arm_base -> arm_v1ab_ortho002 | pitts-test | 129 | 91 | +38 | 0.0124361 |
| arm_base -> arm_v1ab_ortho002 | msls-val | 21 | 27 | -6 | 0.470879 |
| arm_ab -> arm_v4ab_car | pitts-val | 168 | 167 | +1 | 1 |
| arm_ab -> arm_v4ab_car | pitts-test | 139 | 127 | +12 | 0.500097 |
| arm_ab -> arm_v4ab_car | msls-val | 23 | 30 | -7 | 0.410103 |
| arm_ab -> arm_v1ab_ci | pitts-val | 77 | 112 | -35 | 0.0131834 |
| arm_ab -> arm_v1ab_ci | pitts-test | 65 | 64 | +1 | 1 |
| arm_ab -> arm_v1ab_ci | msls-val | 11 | 25 | -14 | 0.0288167 |
| arm_ab -> arm_v1ab_ortho002 | pitts-val | 124 | 148 | -24 | 0.163021 |
| arm_ab -> arm_v1ab_ortho002 | pitts-test | 118 | 79 | +39 | 0.00663293 |
| arm_ab -> arm_v1ab_ortho002 | msls-val | 17 | 28 | -11 | 0.135156 |
| arm_v4ab_car -> arm_v1ab_ci | pitts-val | 159 | 195 | -36 | 0.0627006 |
| arm_v4ab_car -> arm_v1ab_ci | pitts-test | 135 | 146 | -11 | 0.550885 |
| arm_v4ab_car -> arm_v1ab_ci | msls-val | 23 | 30 | -7 | 0.410103 |
| arm_v4ab_car -> arm_v1ab_ortho002 | pitts-val | 144 | 169 | -25 | 0.174825 |
| arm_v4ab_car -> arm_v1ab_ortho002 | pitts-test | 124 | 97 | +27 | 0.0800647 |
| arm_v4ab_car -> arm_v1ab_ortho002 | msls-val | 26 | 30 | -4 | 0.68888 |
| arm_v1ab_ci -> arm_v1ab_ortho002 | pitts-val | 139 | 128 | +11 | 0.540624 |
| arm_v1ab_ci -> arm_v1ab_ortho002 | pitts-test | 128 | 90 | +38 | 0.0120368 |
| arm_v1ab_ci -> arm_v1ab_ortho002 | msls-val | 23 | 20 | +3 | 0.760792 |

## Final query cluster redundancy,322 FP32

| Model | Dataset | Queries | Signed offdiag cosine mean | Squared offdiag mean |
|---|---|---:|---:|---:|
| arm_base | pitts-test | 6816 | 0.20632048 | not recorded |
| arm_base | msls-val | 740 | 0.16622997 | not recorded |
| arm_ab | pitts-test | 6816 | 0.20647950 | not recorded |
| arm_ab | msls-val | 740 | 0.16432115 | not recorded |
| arm_v4ab_car | pitts-test | 6816 | 0.13639848 | 0.06402690 |
| arm_v4ab_car | msls-val | 740 | 0.10902218 | 0.04741802 |
| arm_v1ab_ci | pitts-test | 6816 | 0.20586572 | 0.10833999 |
| arm_v1ab_ci | msls-val | 740 | 0.16526931 | 0.07986123 |
| arm_v1ab_ortho002 | pitts-test | 6816 | 0.17877405 | 0.08954880 |
| arm_v1ab_ortho002 | msls-val | 740 | 0.14544362 | 0.06714410 |

## Scope and attribution

A rho.25/B2independent EMA rho.15,originalCLS/score/Sinkhorn/dustbin unchanged. CI-only adds unchanged v4 LN128/Linear64x64/GELU/zeroLinear128x128/rho.15 before cluster norm,20,800params. Ortho-only has no interaction parameters,3,822,083params like v1AB.
CI-only train loss strictly MS;no orthogonal Gram computed,ortho logNone,weighted contribution0. Ortho-only per-image FP32Gram penalties returned explicitly through checkpoint,concatenated overfull128 then averaged atweight.02. All64*63offdiagonal squared entries,diagonal excluded. Standard inference does not compute orthogonal loss.
A/B/SALAD init matchesv1 and CI init matchesv4 directly. Both zero-step descriptors match original SALAD;original128x64 cluster flatten preserved. Orthogonal/identical basis tests0/1 and3step finite trainable gradients/frozen DINOgradNone checks pass.
AB->CI-only isolates network atlambda0;AB->ortho002 isolates.02 regularizer absentnetwork. CI-only vsreusedv4 isolates adding.1 regularization withnetwork. Ortho002 vsv4 changes BOTH network andweight,so is not same-architecture evidence of lowering.1to.02 or a complete fixed-weight2x2.
Final-query signed/squared means follow v1diagnosis layout and per-cluster normalization,all6816/740queries. Signed mean alone does not establish harmful redundancy;lower cosine alone does not establish useful retrieval gain.
Dropout.3/checkpoint RNG preserved;CPU/CUDA/Python/NumPy random states saved for resume. No intermediate public checkpoint/seed/EMA selection. Single-seed pairedp uncorrected. Full-modelFP32 batch1 latency onsharedGPU;reference latency reused.Historical sources/weights read-only.
