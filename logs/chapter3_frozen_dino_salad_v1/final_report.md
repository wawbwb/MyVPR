# Fully frozen DINOv2 + SALAD: four-arm structural ablation

Baseline uses the unmodified repository SALAD architecture (CVPR2024), retrained under the user frozen-DINO/2000-step protocol. This does not reproduce the original paper checkpoint or its full training protocol.
All arms: original cached Meta DINOv2-B/14, all12 blocks and final norm frozen/eval/no_grad; seed42, 2000 live GSV280 updates, final weights evaluated at322 only; 8448-d L2-normalized descriptors. All arms use MS only, no margin or anchor loss, no hashes/downloads.

Backbone: Local original Meta DINOv2 ViT-B/14 pretrained checkpoint; `/home/wt/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth`.
Feature policy: All12 blocks and final norm frozen/eval/no_grad; raw L8/L10; post-norm L12 and CLS.

Common batch: 32 places x4 views = 128 images; microbatch 8, one shared-batch loss/backward/update.
AdamW: all trainable A/B/C/SALAD lr3e-4 wd1e-3; warmup100 then cosine to0 at2000, globalclip1. No persistent feature cache.

| Model | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |
|---|---:|---|---|---|---:|
| arm_base | 1.411009 | 7042/7608 (92.5605%) | 6128/6816 (89.9061%) | 639/740 (86.3514%) | 22.962 |
| arm_a | 2.640707 | 7060/7608 (92.7971%) | 6118/6816 (89.7594%) | 633/740 (85.5405%) | 24.102 |
| arm_ab | 3.822083 | 7085/7608 (93.1257%) | 6127/6816 (89.8914%) | 644/740 (87.0270%) | 25.808 |
| arm_abc | 5.599235 | 7068/7608 (92.9022%) | 6145/6816 (90.1555%) | 644/740 (87.0270%) | 23.782 |

## R@1 / R@5 / R@10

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
| arm_abc | pitts-val | [7068, 7524, 7574] | [92.9022, 98.8959, 99.5531] |
| arm_abc | pitts-test | [6145, 6530, 6632] | [90.1555, 95.804, 97.3005] |
| arm_abc | msls-val | [644, 692, 710] | [87.027, 93.5135, 95.9459] |

## Paired query flips

| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| arm_base -> arm_a | pitts-val | 114 | 96 | +18 | 0.240682 |
| arm_base -> arm_a | pitts-test | 70 | 80 | -10 | 0.46255 |
| arm_base -> arm_a | msls-val | 12 | 18 | -6 | 0.361595 |
| arm_a -> arm_ab | pitts-val | 119 | 94 | +25 | 0.0998562 |
| arm_a -> arm_ab | pitts-test | 86 | 77 | +9 | 0.531045 |
| arm_a -> arm_ab | msls-val | 22 | 11 | +11 | 0.0801433 |
| arm_ab -> arm_abc | pitts-val | 95 | 112 | -17 | 0.266061 |
| arm_ab -> arm_abc | pitts-test | 89 | 71 | +18 | 0.178777 |
| arm_ab -> arm_abc | msls-val | 14 | 14 | +0 | 1 |
| arm_base -> arm_ab | pitts-val | 137 | 94 | +43 | 0.00560407 |
| arm_base -> arm_ab | pitts-test | 84 | 85 | -1 | 1 |
| arm_base -> arm_ab | msls-val | 19 | 14 | +5 | 0.48685 |
| arm_base -> arm_abc | pitts-val | 123 | 97 | +26 | 0.0916654 |
| arm_base -> arm_abc | pitts-test | 100 | 83 | +17 | 0.236823 |
| arm_base -> arm_abc | msls-val | 18 | 13 | +5 | 0.47313 |

## Attribution and limitations

Base -> A -> AB -> ABC tests structural additions under the identical pure MS loss, schedules and common initial parameters. C jointly changes score-input context and global token fusion; this matrix cannot separately isolate its two subcomponents. Every arm starts fresh; no inter-arm trained weight transfer.
Directly uses src.models.aggregators.salad.SALAD(num_channels=768,num_clusters=64,cluster_dim=128,token_dim=256,dropout=.3). Base/A/AB pass the unchanged post-norm CLS; ABC fuses it with the enhanced spatial mean. Sinkhorn and output normalization follow the original formula. SALAD is randomly initialized and trained, rather than loaded from a published checkpoint.
Frozen L8/L10 remain raw anchors; L12 and CLS use the frozen official final norm. All12 blocks and norm stay outside the trainable model and execute under no_grad/eval. No copied tail, trainable norm or backbone parameters exist in the optimizer.
A/B preserve prior structures, rhoA=.25 and each B rho=.15. A/B are zero-residual initialized, and base/A/AB match at step0 in eval. C score-context is zero residual initially, but its randomly initialized token gate mixes CLS and spatial mean, so ABC is not an identity initializer. All shared A/B/SALAD weights match initially.
A includes both L12 anchor and cross-layer complement; its total gain does not isolate the cross-layer branch. Each B radius is local, not a global composition bound.
SALAD dropout stays at official .3 in training and is disabled in eval. Non-reentrant checkpoint preserves dropout RNG; checkpoints restore CPU/CUDA/Python/NumPy RNG on resume. All arms share common initial RNG and identical image schedules.
All four arms use GPS50m-safe MultiSimilarityLoss/Miner only. No margin loss, distillation, anchor or phase switching. Residual diagnostics c.score_context measure bounded score-input changes; c measures fused-token change relative to original CLS, not an additional spatial residual bound.
CA-SALAD adds DWConv3x3(768groups,biasFalse), GELU, zero Conv1x1(768->768,biasFalse), then rho.15 RMS-tanh only before SALAD.score. cluster_features still reads unmodified X_out. Its original learned scalar dustbin is unchanged; context may indirectly affect dustbin assignments through Sinkhorn, but this is not a new patch-dependent dustbin head.
CA token fusion uses sigmoid Linear1536->768 on [post-norm CLS,mean(X_out)] and a convex mixture before the original token_features. Output normalization, cluster aggregation and log_optimal_transport(iterations3) follow the original SALAD formula. The copied formula is checked numerically against original SALAD when score residual is zero and both token inputs coincide.
Previous results showed limited gains with FT2 but did not directly establish gradient conflict as a cause. This experiment tests a fully frozen alternative; it does not by itself establish prior gradient competition.
No intermediate public checkpoint/seed/EMA selection. Single-seed paired tests are uncorrected for multiple comparisons. FP32 latency is full-model batch1 with10 warmups/50 samples on a shared GPU. Historical directories and cached weights stay read-only.
