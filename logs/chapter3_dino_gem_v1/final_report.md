# Frozen DINOv2 + GeM: single-stage incremental ablation

All four arms: seed 42, 2000 updates, live GSV images at 280; final step only, three public sets at 322; 768-d L2-normalized descriptors. No BoQ pooling or BoQ teacher; no anchor loss; no hashes or network downloads.

Backbone: Local original Meta DINOv2 ViT-B/14 pretrained checkpoint; `/home/wt/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth`.
Feature policy: Raw block outputs 8/10/12; no external final norm, consistent with historical Anchored-CCF inputs.

Common batch: 32 places x 4 views = 128 images; microbatch 8, one shared-batch metric loss/backward/update. Frozen features are not cached between steps.

| Model | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |
|---|---:|---|---|---|---:|
| arm_base | 0.592129 | 6676/7608 (87.7497%) | 5751/6816 (84.3750%) | 355/740 (47.9730%) | 20.488 |
| arm_a | 1.821827 | 6782/7608 (89.1430%) | 5860/6816 (85.9742%) | 406/740 (54.8649%) | 22.464 |
| arm_ab | 3.003203 | 6794/7608 (89.3007%) | 5910/6816 (86.7077%) | 449/740 (60.6757%) | 26.493 |
| arm_abc | 4.331267 | 6874/7608 (90.3523%) | 5930/6816 (87.0012%) | 462/740 (62.4324%) | 22.472 |

## R@1 / R@5 / R@10

| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |
|---|---|---|---|
| arm_base | pitts-val | [6676, 7388, 7498] | [87.7497, 97.1083, 98.5542] |
| arm_base | pitts-test | [5751, 6335, 6477] | [84.375, 92.9431, 95.0264] |
| arm_base | msls-val | [355, 438, 476] | [47.973, 59.1892, 64.3243] |
| arm_a | pitts-val | [6782, 7417, 7526] | [89.143, 97.4895, 98.9222] |
| arm_a | pitts-test | [5860, 6370, 6510] | [85.9742, 93.4566, 95.5106] |
| arm_a | msls-val | [406, 492, 522] | [54.8649, 66.4865, 70.5405] |
| arm_ab | pitts-val | [6794, 7429, 7532] | [89.3007, 97.6472, 99.0011] |
| arm_ab | pitts-test | [5910, 6394, 6527] | [86.7077, 93.8087, 95.76] |
| arm_ab | msls-val | [449, 522, 552] | [60.6757, 70.5405, 74.5946] |
| arm_abc | pitts-val | [6874, 7443, 7537] | [90.3523, 97.8312, 99.0668] |
| arm_abc | pitts-test | [5930, 6401, 6538] | [87.0012, 93.9114, 95.9214] |
| arm_abc | msls-val | [462, 539, 569] | [62.4324, 72.8378, 76.8919] |

## Paired query flips

| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| arm_base -> arm_a | pitts-val | 182 | 76 | +106 | 3.33667e-11 |
| arm_base -> arm_a | pitts-test | 174 | 65 | +109 | 1.14392e-12 |
| arm_base -> arm_a | msls-val | 57 | 6 | +51 | 1.63957e-11 |
| arm_a -> arm_ab | pitts-val | 104 | 92 | +12 | 0.432111 |
| arm_a -> arm_ab | pitts-test | 98 | 48 | +50 | 4.26635e-05 |
| arm_a -> arm_ab | msls-val | 49 | 6 | +43 | 1.82283e-09 |
| arm_ab -> arm_abc | pitts-val | 238 | 158 | +80 | 6.82197e-05 |
| arm_ab -> arm_abc | pitts-test | 150 | 130 | +20 | 0.256139 |
| arm_ab -> arm_abc | msls-val | 37 | 24 | +13 | 0.123731 |
| arm_base -> arm_ab | pitts-val | 235 | 117 | +118 | 3.08544e-10 |
| arm_base -> arm_ab | pitts-test | 232 | 73 | +159 | 1.87212e-20 |
| arm_base -> arm_ab | msls-val | 98 | 4 | +94 | 1.74596e-24 |
| arm_base -> arm_abc | pitts-val | 362 | 164 | +198 | 3.49758e-18 |
| arm_base -> arm_abc | pitts-test | 298 | 119 | +179 | 8.23615e-19 |
| arm_base -> arm_abc | msls-val | 117 | 10 | +107 | 2.68343e-24 |

## Interpretation and scope

The comparison base -> A -> AB isolates structural additions A and B. AB -> ABC measures the combined C intervention (regional pooling AND the margin loss); it does not isolate those two contributions.
A and each B block start as exact zero residuals. The specified C region projection and sigmoid mixture change the initial readout; no claim of C identity initialization is made. Shared A/B/GeM/LN/Linear parameters have identical initialization across arms.
This is an independently trained 768-d GeM baseline, not the previous 12288-d BoQ baseline. Dimension and descriptor storage decrease 16-fold; this does not imply a 16-fold latency improvement.
p-values are single-seed exact paired tests without multiple-comparison correction. Latency includes backbone and full head in FP32, batch 1, 10 warmups and 50 timed forwards; shared GPU contention may affect timings. No EMA, intermediate public checkpoints or seed selection.
Frozen DINO stays eval/no_grad, including all 12 blocks. Raw block 8/10/12 features are retained to match the verified Anchored-CCF input convention. GeM clamps features at 1e-6 and computes powers in FP32; the 2x2 region path uses average pooling exactly as specified.
A uses the full 1,229,698-parameter CleanCRG equivalent of the complete AnchoredConditionalNeck, with last-layer-only anchor plus the two cross-layer conditional branches; rho A=.25. B has two independently initialized 768-channel EMA-Res blocks (32 groups, 24 channels/group), each rho=.15.
A residual radius and each B residual radius are local bounds, not a single global bound on the composition. Baseline/A/AB use GPS-50m-filtered MultiSimilarity alone. ABC adds .5 * mean(ReLU(.10 + hardest GPS-25m-negative - hardest-positive)); only that additional term has a strict zero-gradient dead zone.
