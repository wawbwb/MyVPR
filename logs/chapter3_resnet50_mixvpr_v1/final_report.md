# ResNet50 + MixVPR, incremental ablation

Official repository architecture, ImageNet1K V1 local weights; fresh training under the requested protocol. These are not published checkpoint scores. No downloads or hashes. All arms seed42, 3000 single-stage updates, 320 training and final-only 320 evaluation, 4096-d unit descriptors.
Frozen stem/layer1/layer2 eval/no_grad; layer3 trainable, including BN affine and running statistics. Training microbatches use their own BN statistics; recomputation restores running buffers to prevent duplicate updates. Effective full batch jointly computes one GPS50m MS loss and one backward/update.
A: multiscale anchored pyramid, radius .25. B: two independent EMA-Res, radius .15. C: slot-mean-conditioned additive channel residual, radius .15, after row_proj, plus .05 off-diagonal squared slot Gram regularizer. Slot normalization is only for the regularizer; official flatten/L2 output preserved.

Batch 32 places x4; microbatch 8. AdamW layer3 1e-4/wd1e-4, heads3e-4/wd1e-3; warmup150/cosine0; clip1. Precision torch.bfloat16.

| Model | Trainable M | Pitts-val R@1 | Pitts-test R@1 | MSLS R@1 | FP32 ms |
|---|---:|---|---|---|---:|
| arm_base | 9.435972 | 6811/7608 (89.5242%) | 5863/6816 (86.0182%) | 498/740 (67.2973%) | 4.767 |
| arm_a | pending | pending | pending | pending | pending |
| arm_ab | pending | pending | pending | pending | pending |
| arm_abc | pending | pending | pending | pending | pending |

| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |
|---|---|---|---|
| arm_base | pitts-val | [6811, 7361, 7454] | [89.5242, 96.7534, 97.9758] |
| arm_base | pitts-test | [5863, 6355, 6486] | [86.0182, 93.2365, 95.1585] |
| arm_base | msls-val | [498, 569, 597] | [67.2973, 76.8919, 80.6757] |

| Comparison | Dataset | Rank | Wins | Losses | Net | Exact paired p |
|---|---|---:|---:|---:|---:|---:|

Single seed; paired p values are uncorrected. Shared GPU latency can reflect contention. C network and regularizer are jointly added, so AB->ABC does not independently identify their effects. No intermediate checkpoint selection. Historical directories remain read-only.

Stopped by explicit user request. arm_base is complete; arm_a partial checkpoint retained; arm_a/arm_ab/arm_abc cancelled. No additional training/evaluation queued.
