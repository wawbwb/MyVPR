# DINOv2 FT2 + SALAD: four-arm single-stage ablation

Baseline uses the unmodified repository SALAD architecture (CVPR2024), retrained under the user FT2/2000-step protocol. These are not claimed to reproduce the original paper checkpoint or its full training protocol.
All arms: cached original Meta DINOv2-B/14; train blocks10/11 and final norm, freeze first10 blocks; seed42, 2000 live GSV280 updates, final weights evaluated at322 only; 8448-d L2-normalized descriptors. No teacher/BoQ/anchor loss, no hashes or downloads.

Backbone: Local original Meta DINOv2 ViT-B/14 pretrained checkpoint; `/home/wt/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth`.
Feature policy: L8/L10 raw frozen anchors; trainable blocks[10:12] followed by trainable official norm for L12.

Common batch: 32 places x4 views = 128 images; microbatch 8, one shared-batch loss/backward/update.
AdamW: tail blocks/norm lr2e-5 wd1e-4; head lr3e-4 wd1e-3. Both warmup100 then cosine to0 at2000, globalclip1. No persistent feature cache.

| Model | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |
|---|---:|---|---|---|---:|
| arm_base | 15.591361 | 7082/7608 (93.0862%) | 6189/6816 (90.8011%) | 660/740 (89.1892%) | 23.884 |
| arm_a | 16.821059 | 7088/7608 (93.1651%) | 6179/6816 (90.6543%) | 651/740 (87.9730%) | 24.283 |
| arm_ab | 18.002435 | 7113/7608 (93.4937%) | 6178/6816 (90.6397%) | 652/740 (88.1081%) | 24.696 |
| arm_abc | 18.002435 | 7054/7608 (92.7182%) | 6124/6816 (89.8474%) | 644/740 (87.0270%) | 27.341 |

## R@1 / R@5 / R@10

| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |
|---|---|---|---|
| arm_base | pitts-val | [7082, 7505, 7566] | [93.0862, 98.6462, 99.4479] |
| arm_base | pitts-test | [6189, 6558, 6649] | [90.8011, 96.2148, 97.5499] |
| arm_base | msls-val | [660, 707, 714] | [89.1892, 95.5405, 96.4865] |
| arm_a | pitts-val | [7088, 7507, 7565] | [93.1651, 98.6725, 99.4348] |
| arm_a | pitts-test | [6179, 6534, 6644] | [90.6543, 95.8627, 97.4765] |
| arm_a | msls-val | [651, 705, 714] | [87.973, 95.2703, 96.4865] |
| arm_ab | pitts-val | [7113, 7511, 7570] | [93.4937, 98.725, 99.5005] |
| arm_ab | pitts-test | [6178, 6541, 6636] | [90.6397, 95.9654, 97.3592] |
| arm_ab | msls-val | [652, 700, 709] | [88.1081, 94.5946, 95.8108] |
| arm_abc | pitts-val | [7054, 7516, 7570] | [92.7182, 98.7907, 99.5005] |
| arm_abc | pitts-test | [6124, 6513, 6611] | [89.8474, 95.5546, 96.9924] |
| arm_abc | msls-val | [644, 701, 712] | [87.027, 94.7297, 96.2162] |

## Paired query flips

| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| arm_base -> arm_a | pitts-val | 108 | 102 | +6 | 0.730161 |
| arm_base -> arm_a | pitts-test | 83 | 93 | -10 | 0.497629 |
| arm_base -> arm_a | msls-val | 13 | 22 | -9 | 0.175465 |
| arm_a -> arm_ab | pitts-val | 130 | 105 | +25 | 0.117257 |
| arm_a -> arm_ab | pitts-test | 84 | 85 | -1 | 1 |
| arm_a -> arm_ab | msls-val | 17 | 16 | +1 | 1 |
| arm_ab -> arm_abc | pitts-val | 104 | 163 | -59 | 0.000367178 |
| arm_ab -> arm_abc | pitts-test | 96 | 150 | -54 | 0.000695655 |
| arm_ab -> arm_abc | msls-val | 13 | 21 | -8 | 0.229481 |
| arm_base -> arm_ab | pitts-val | 132 | 101 | +31 | 0.0491386 |
| arm_base -> arm_ab | pitts-test | 87 | 98 | -11 | 0.462303 |
| arm_base -> arm_ab | msls-val | 11 | 19 | -8 | 0.200488 |
| arm_base -> arm_abc | pitts-val | 125 | 153 | -28 | 0.105202 |
| arm_base -> arm_abc | pitts-test | 90 | 155 | -65 | 3.9356e-05 |
| arm_base -> arm_abc | msls-val | 12 | 28 | -16 | 0.016589 |

## Attribution and limitations

Base -> A -> AB isolates the sequential module additions under MS loss. AB -> ABC isolates the additional dead-zone margin under exactly identical architecture, initial weights and batches. C adds zero parameters and zero inference operations. Every arm starts from original Meta initialization in one stage; no inter-arm weight transfer.
Directly uses src.models.aggregators.salad.SALAD(num_channels=768,num_clusters=64,cluster_dim=128,token_dim=256,dropout=.3). Its internal Sinkhorn and normalization are unchanged. Inputs are enhanced post-norm patch features and the unchanged post-norm CLS token. SALAD is randomly initialized and trained, rather than loaded from a published SALAD checkpoint.
Frozen L8/L10 remain raw anchors. Each student owns independent trainable copies of blocks10/11 and norm. The shared frozen Meta source is outside the student; only its first10 blocks are used. Evaluation uses the trained student tail and norm.
A/B preserve the current sgem_ft2 structures, rhoA=.25 and each B rho=.15; A receives post-norm L12. A/B start as exact zero residuals. All arms initially produce identical descriptors in eval mode. AB and ABC have exactly identical complete initial states.
A includes both L12 anchor and cross-layer complement; its total gain does not isolate the cross-layer branch. Each B radius is local, not a global composition bound.
SALAD dropout stays at official .3 in training and is disabled in eval. Non-reentrant checkpoint preserves dropout RNG; checkpoints restore CPU/CUDA/Python/NumPy RNG on resume. All arms share common initial RNG and identical image schedules.
Base/A/AB use GPS50m-safe MultiSimilarityLoss/Miner only. ABC adds .5*mean(ReLU(.10+hardest GPS25m-negative-hardest-positive)); only this additional term has strict zero-gradient dead zone.
No intermediate public checkpoint/seed/EMA selection. Single-seed paired tests are uncorrected for multiple comparisons. FP32 latency is full-model batch1 with10 warmups/50 samples on a shared GPU. Historical directories and cached weights stay read-only.
