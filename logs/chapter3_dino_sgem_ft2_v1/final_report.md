# DINOv2 FT2 + Signed-GeM: five-arm single-stage ablation

All arms: original cached Meta DINOv2-B/14; train blocks[10], blocks[11] and final norm, freeze first10 blocks; seed42, 2000 updates, live GSV280, final weights evaluated at322 only; 768-d L2-normalized descriptors. No teacher/BoQ or anchor loss; no hashes/downloads.

Backbone: Local original Meta DINOv2 ViT-B/14 pretrained checkpoint; `/home/wt/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth`.
Feature policy: L8/L10 raw frozen anchors; trainable blocks[10:12] followed by trainable official norm for L12.

Common batch: 32 places x4 views = 128 images; microbatch 8, one shared-batch loss/backward/update.
AdamW: tail blocks/norm lr2e-5 wd1e-4; head lr3e-4 wd1e-3. Both warmup100 then cosine to0 at2000, globalclip1. No persistent feature cache.

| Model | Trainable Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | FP32 latency ms |
|---|---:|---|---|---|---:|
| arm_base | 14.772481 | 6713/7608 (88.2361%) | 5908/6816 (86.6784%) | 536/740 (72.4324%) | 22.176 |
| arm_a | 16.002179 | 6707/7608 (88.1572%) | 5882/6816 (86.2969%) | 547/740 (73.9189%) | 22.308 |
| arm_ab | 17.183555 | 6736/7608 (88.5384%) | 5904/6816 (86.6197%) | 551/740 (74.4595%) | 22.280 |
| arm_abc_struct | 18.511619 | 6758/7608 (88.8275%) | 5899/6816 (86.5464%) | 552/740 (74.5946%) | 22.980 |
| arm_abc_full | 18.511619 | 6715/7608 (88.2624%) | 5909/6816 (86.6931%) | 555/740 (75.0000%) | 23.504 |

## R@1 / R@5 / R@10

| Model | Dataset | Hits@1/5/10 | Percent@1/5/10 |
|---|---|---|---|
| arm_base | pitts-val | [6713, 7437, 7548] | [88.2361, 97.7524, 99.2114] |
| arm_base | pitts-test | [5908, 6451, 6580] | [86.6784, 94.645, 96.5376] |
| arm_base | msls-val | [536, 636, 666] | [72.4324, 85.9459, 90.0] |
| arm_a | pitts-val | [6707, 7430, 7533] | [88.1572, 97.6604, 99.0142] |
| arm_a | pitts-test | [5882, 6432, 6563] | [86.2969, 94.3662, 96.2881] |
| arm_a | msls-val | [547, 633, 666] | [73.9189, 85.5405, 90.0] |
| arm_ab | pitts-val | [6736, 7446, 7532] | [88.5384, 97.8707, 99.0011] |
| arm_ab | pitts-test | [5904, 6425, 6569] | [86.6197, 94.2635, 96.3762] |
| arm_ab | msls-val | [551, 647, 679] | [74.4595, 87.4324, 91.7568] |
| arm_abc_struct | pitts-val | [6758, 7439, 7528] | [88.8275, 97.7787, 98.9485] |
| arm_abc_struct | pitts-test | [5899, 6451, 6602] | [86.5464, 94.645, 96.8603] |
| arm_abc_struct | msls-val | [552, 645, 670] | [74.5946, 87.1622, 90.5405] |
| arm_abc_full | pitts-val | [6715, 7438, 7534] | [88.2624, 97.7655, 99.0273] |
| arm_abc_full | pitts-test | [5909, 6438, 6573] | [86.6931, 94.4542, 96.4349] |
| arm_abc_full | msls-val | [555, 650, 671] | [75.0, 87.8378, 90.6757] |

## Paired query flips

| Reference -> Candidate | Dataset | Wins | Losses | Net | Exact two-sided p |
|---|---|---:|---:|---:|---:|
| arm_base -> arm_a | pitts-val | 332 | 338 | -6 | 0.846846 |
| arm_base -> arm_a | pitts-test | 202 | 228 | -26 | 0.227928 |
| arm_base -> arm_a | msls-val | 57 | 46 | +11 | 0.324479 |
| arm_a -> arm_ab | pitts-val | 312 | 283 | +29 | 0.250994 |
| arm_a -> arm_ab | pitts-test | 236 | 214 | +22 | 0.322201 |
| arm_a -> arm_ab | msls-val | 60 | 56 | +4 | 0.780739 |
| arm_ab -> arm_abc_struct | pitts-val | 331 | 309 | +22 | 0.406503 |
| arm_ab -> arm_abc_struct | pitts-test | 233 | 238 | -5 | 0.853795 |
| arm_ab -> arm_abc_struct | msls-val | 58 | 57 | +1 | 1 |
| arm_abc_struct -> arm_abc_full | pitts-val | 298 | 341 | -43 | 0.0965376 |
| arm_abc_struct -> arm_abc_full | pitts-test | 254 | 244 | +10 | 0.68677 |
| arm_abc_struct -> arm_abc_full | msls-val | 57 | 54 | +3 | 0.84955 |
| arm_base -> arm_ab | pitts-val | 329 | 306 | +23 | 0.382654 |
| arm_base -> arm_ab | pitts-test | 225 | 229 | -4 | 0.88805 |
| arm_base -> arm_ab | msls-val | 55 | 40 | +15 | 0.150518 |
| arm_base -> arm_abc_struct | pitts-val | 347 | 302 | +45 | 0.0840615 |
| arm_base -> arm_abc_struct | pitts-test | 228 | 237 | -9 | 0.710687 |
| arm_base -> arm_abc_struct | msls-val | 64 | 48 | +16 | 0.156066 |
| arm_base -> arm_abc_full | pitts-val | 354 | 352 | +2 | 0.969982 |
| arm_base -> arm_abc_full | pitts-test | 256 | 255 | +1 | 1 |
| arm_base -> arm_abc_full | msls-val | 65 | 46 | +19 | 0.0870891 |

## Attribution and limitations

AB -> ABC_struct isolates the regional aggregation change under MS loss; ABC_struct -> ABC_full isolates adding the dead-zone margin under identical architecture, initial weights and batches. Every arm trains from original Meta initialization in one stage; no inter-arm weight transfer.
Versus dino_gem_v1, the base changes signed pooling, backbone fine-tuning AND L12 final normalization together. This run cannot separately establish how much each change caused the previous gap. Signed responses may cancel; improvement is a hypothesis, not guaranteed.
Frozen L8/L10 remain raw anchors. Each student owns independent trainable copies of blocks10/11 and norm. The shared frozen Meta source is outside the student; only its first10 blocks are used. Evaluation uses the trained student tail and norm.
A/B are unchanged from v1, rhoA=.25 and each B rho=.15; A receives post-norm L12. A/B start as exact zero residuals. C follows the requested random regional projection/sigmoid formula and is not identity initialized. All common parameters match, and the two C arms have exactly identical complete initial states.
A includes both L12 anchor and cross-layer complement; its total gain does not isolate the cross-layer branch. Each B radius is local, not a global composition bound.
SignedGeM p starts3, forward-clamped[1,6], FP32 signed-power mean and inverse power with magnitude floor1e-6. Regional pooling is2x2 average pooling.
Base/A/AB/ABC_struct use GPS50m-safe MultiSimilarityLoss/Miner only. ABC_full adds .5*mean(ReLU(.10+hardest GPS25m-negative-hardest-positive)); only this additional term has strict zero-gradient dead zone.
No intermediate public checkpoint/seed/EMA selection. Single-seed paired tests are uncorrected for multiple comparisons. FP32 latency is full-model batch1 with10 warmups/50 samples on a shared GPU. Historical directories and cached weights stay read-only.
