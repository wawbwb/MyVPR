# SALAD official-protocol A / AB / ABC ablation v1

Baseline uses read-only final epoch4 weights from chapter3_salad_official_base; never retrained or modified. New arms start independently from original Meta DINO and exactly the same seeded initial SALAD weights. No downloads, hashes, Pitts-val evaluation, or intermediate test-based checkpoint/EMA/seed selection.
All train:62514places exactly once each of4epochs/4168updates,60placesx4images (last54places), micro60BF16 GradCache, train224 RandAugment3 bilinear, final322FP32. Frozen blocks0-7; train8-11+norm. AdamW6e-5/wd1e-4, warmup200 then linear to1.2e-5, clip1. MS alpha1/beta50/base0, cosine miner epsilon.1, GPS50m filter. Same baseline schedule/index/view and augmentation rule, saved CPU/CUDA RNG for dropout replay.
A: unchanged sealed full1229698parameter CleanCRG/AnchoredCCF, L12-only anchor plus true rawL8/rawL10/postnormL12 ConditionalComplement, rho.05, zero output projections. CLS passes directly. B: two independent original768-channel/G32 EMARes blocks, rho.15, zero outputs. C: same AB architecture/initialization; only MS+.02 offdiag64clusterGram squared. Pass2 adds per-image ortho weighted by micro_bs/full_bs, one full-batch MS derivative and one optimizer update.
These retain the baseline user-specified deviations from official public code (weight decay,warmup,GPS filter); this is internally matched ablation, not a claim of all-settings paper reproduction.

## Added benchmark validation

- nordland: 27592references, 27592queries. Nordland Patch-NetVLAD mirror, published pseudo-UTM radius25m. All indexed paths/unique IDs/counts/nonzero sizes;32sample image decodes. Every image decoded again during actual evaluation. No byte-integrity/hash claim.
- amstertime: 1231references, 1231queries. AmsterTime official paired cross-domain retrieval, both directions. All indexed paths/unique IDs/counts/nonzero sizes;32sample image decodes. Every image decoded again during actual evaluation. No byte-integrity/hash claim.
Nordland is the existing Patch-NetVLAD mirror with author-provided pseudo-UTM25m labels, approximately10frames; it is NOT the SALAD VPR-Bench split with precomputedGT, so do not compare its R@1 directly to paper76.0. No new coordinates or labels assigned.
AmsterTime uses the official local image_pairs.csv, both old->new/new->old and combined2462directional queries, following author evaluation code. Directions reuse1231physical pairs; combined p values are descriptive, with direction-specific tests also supplied.
Protocol sources: https://github.com/serizba/salad/blob/main/dataloaders/val/NordlandDataset.py ; https://github.com/gmberton/VPR-datasets-downloader#nordland ; https://github.com/seyrankhademi/AmsterTime/blob/master/amstertime/eval.py

## Recall and exact hits

| Model | Dataset | Queries | R@1 | R@5 | R@10 | Delta R@1 vs base |
|---|---|---:|---|---|---|---:|
| salad_base | pitts-test | 6816 | 6272 (92.0188%) | 6555 (96.1708%) | 6641 (97.4325%) | +0 |
| salad_base | msls-val | 740 | 681 (92.0270%) | 710 (95.9459%) | 713 (96.3514%) | +0 |
| salad_base | nordland | 27592 | 21807 (79.0338%) | 24727 (89.6166%) | 25600 (92.7805%) | +0 |
| salad_base | amstertime | 2462 | 1415 (57.4736%) | 1936 (78.6353%) | 2071 (84.1186%) | +0 |
| salad_base | AmsterTime old_to_new | 1231 | 698 (56.7019%) | 966 (78.4728%) | 1023 (83.1032%) | see combined |
| salad_base | AmsterTime new_to_old | 1231 | 717 (58.2453%) | 970 (78.7977%) | 1048 (85.1340%) | see combined |
| arm_a | pitts-test | 6816 | 6262 (91.8721%) | 6566 (96.3322%) | 6650 (97.5646%) | -10 |
| arm_a | msls-val | 740 | 672 (90.8108%) | 714 (96.4865%) | 721 (97.4324%) | -9 |
| arm_a | nordland | 27592 | 21402 (77.5660%) | 24394 (88.4097%) | 25359 (91.9071%) | -405 |
| arm_a | amstertime | 2462 | 1424 (57.8392%) | 1947 (79.0820%) | 2067 (83.9561%) | +9 |
| arm_a | AmsterTime old_to_new | 1231 | 716 (58.1641%) | 969 (78.7165%) | 1028 (83.5093%) | see combined |
| arm_a | AmsterTime new_to_old | 1231 | 708 (57.5142%) | 978 (79.4476%) | 1039 (84.4029%) | see combined |
| arm_ab | pitts-test | 6816 | 6256 (91.7840%) | 6559 (96.2295%) | 6648 (97.5352%) | -16 |
| arm_ab | msls-val | 740 | 682 (92.1622%) | 712 (96.2162%) | 716 (96.7568%) | +1 |
| arm_ab | nordland | 27592 | 21573 (78.1857%) | 24566 (89.0331%) | 25466 (92.2949%) | -234 |
| arm_ab | amstertime | 2462 | 1443 (58.6109%) | 1933 (78.5134%) | 2061 (83.7124%) | +28 |
| arm_ab | AmsterTime old_to_new | 1231 | 728 (59.1389%) | 958 (77.8229%) | 1025 (83.2656%) | see combined |
| arm_ab | AmsterTime new_to_old | 1231 | 715 (58.0829%) | 975 (79.2039%) | 1036 (84.1592%) | see combined |
| arm_abc | pitts-test | 6816 | 6299 (92.4149%) | 6553 (96.1414%) | 6625 (97.1978%) | +27 |
| arm_abc | msls-val | 740 | 671 (90.6757%) | 711 (96.0811%) | 715 (96.6216%) | -10 |
| arm_abc | nordland | 27592 | 22528 (81.6469%) | 25119 (91.0373%) | 25899 (93.8642%) | +721 |
| arm_abc | amstertime | 2462 | 1432 (58.1641%) | 1963 (79.7319%) | 2093 (85.0122%) | +17 |
| arm_abc | AmsterTime old_to_new | 1231 | 718 (58.3266%) | 977 (79.3664%) | 1045 (84.8903%) | see combined |
| arm_abc | AmsterTime new_to_old | 1231 | 714 (58.0016%) | 986 (80.0975%) | 1048 (85.1340%) | see combined |

## Training and efficiency

| Model | Trainable M | FP32 batch1 latency ms | Train minutes | Peak allocated MiB |
|---|---:|---:|---:|---:|
| salad_base | 29.770177 | 29.066 | 88.48 | 5010.15 |
| arm_a | 30.999875 | 26.710 | 99.60 | 5446.54 |
| arm_ab | 32.181251 | 27.176 | 106.44 | 5940.51 |
| arm_abc | 32.181251 | 19.516 | 88.03 | 5936.31 |
AB and ABC have identical inference operations and parameter counts; separate shared-GPU latency measurements can fluctuate and do not imply a theoretical latency difference. Baseline efficiency values reused from its own run.

## Cluster redundancy and residual activity (query images only; Amster both directions)

| Model | Dataset | Signed offdiag cosine | Squared offdiag mean | A mean ratio | B0 mean ratio | B1 mean ratio |
|---|---|---:|---:|---:|---:|---:|
| salad_base | pitts-test | 0.16520840 | 0.09544984 | 0 | 0 | 0 |
| salad_base | msls-val | 0.12306430 | 0.07003389 | 0 | 0 | 0 |
| salad_base | nordland | 0.19446590 | 0.11335406 | 0 | 0 | 0 |
| salad_base | amstertime | 0.14312316 | 0.07920063 | 0 | 0 | 0 |
| arm_a | pitts-test | 0.16744793 | 0.09684929 | 0.000867 | 0 | 0 |
| arm_a | msls-val | 0.12438259 | 0.06993837 | 0.000825 | 0 | 0 |
| arm_a | nordland | 0.18721393 | 0.11241966 | 0.000988 | 0 | 0 |
| arm_a | amstertime | 0.14330427 | 0.07919688 | 0.000832 | 0 | 0 |
| arm_ab | pitts-test | 0.16495921 | 0.09539364 | 0.000699 | 0.030114 | 0.034338 |
| arm_ab | msls-val | 0.12538405 | 0.06983342 | 0.000705 | 0.030551 | 0.034115 |
| arm_ab | nordland | 0.18400861 | 0.10870129 | 0.000756 | 0.032223 | 0.035964 |
| arm_ab | amstertime | 0.14216991 | 0.07824895 | 0.000687 | 0.030329 | 0.033879 |
| arm_abc | pitts-test | 0.13482381 | 0.07460748 | 0.000817 | 0.033474 | 0.037441 |
| arm_abc | msls-val | 0.09552615 | 0.05328339 | 0.000773 | 0.034459 | 0.038231 |
| arm_abc | nordland | 0.14476945 | 0.08703046 | 0.000978 | 0.037390 | 0.040961 |
| arm_abc | amstertime | 0.11636815 | 0.06161700 | 0.000744 | 0.033990 | 0.037828 |

## Exact paired McNemar tests (two-sided binomial on discordant queries)

| Reference -> candidate | Dataset | Rank | Wins | Losses | Net | p |
|---|---|---:|---:|---:|---:|---:|
| salad_base -> arm_a | pitts-test combined | 1 | 98 | 108 | -10 | 0.530722 |
| salad_base -> arm_a | pitts-test combined | 5 | 60 | 49 | +11 | 0.338185 |
| salad_base -> arm_a | pitts-test combined | 10 | 37 | 28 | +9 | 0.321084 |
| salad_base -> arm_a | msls-val combined | 1 | 13 | 22 | -9 | 0.175465 |
| salad_base -> arm_a | msls-val combined | 5 | 5 | 1 | +4 | 0.21875 |
| salad_base -> arm_a | msls-val combined | 10 | 8 | 0 | +8 | 0.0078125 |
| salad_base -> arm_a | nordland combined | 1 | 1678 | 2083 | -405 | 4.28559e-11 |
| salad_base -> arm_a | nordland combined | 5 | 930 | 1263 | -333 | 1.22136e-12 |
| salad_base -> arm_a | nordland combined | 10 | 685 | 926 | -241 | 2.09432e-09 |
| salad_base -> arm_a | amstertime combined | 1 | 159 | 150 | +9 | 0.649105 |
| salad_base -> arm_a | amstertime combined | 5 | 100 | 89 | +11 | 0.467079 |
| salad_base -> arm_a | amstertime combined | 10 | 69 | 73 | -4 | 0.801339 |
| salad_base -> arm_a | amstertime old_to_new | 1 | 87 | 69 | +18 | 0.173291 |
| salad_base -> arm_a | amstertime old_to_new | 5 | 49 | 46 | +3 | 0.837556 |
| salad_base -> arm_a | amstertime old_to_new | 10 | 36 | 31 | +5 | 0.625407 |
| salad_base -> arm_a | amstertime new_to_old | 1 | 72 | 81 | -9 | 0.517921 |
| salad_base -> arm_a | amstertime new_to_old | 5 | 51 | 43 | +8 | 0.470492 |
| salad_base -> arm_a | amstertime new_to_old | 10 | 33 | 42 | -9 | 0.355699 |
| arm_a -> arm_ab | pitts-test combined | 1 | 93 | 99 | -6 | 0.718319 |
| arm_a -> arm_ab | pitts-test combined | 5 | 53 | 60 | -7 | 0.572656 |
| arm_a -> arm_ab | pitts-test combined | 10 | 31 | 33 | -2 | 0.900653 |
| arm_a -> arm_ab | msls-val combined | 1 | 17 | 7 | +10 | 0.0639147 |
| arm_a -> arm_ab | msls-val combined | 5 | 2 | 4 | -2 | 0.6875 |
| arm_a -> arm_ab | msls-val combined | 10 | 1 | 6 | -5 | 0.125 |
| arm_a -> arm_ab | nordland combined | 1 | 1870 | 1699 | +171 | 0.00442606 |
| arm_a -> arm_ab | nordland combined | 5 | 1181 | 1009 | +172 | 0.000256414 |
| arm_a -> arm_ab | nordland combined | 10 | 879 | 772 | +107 | 0.00906707 |
| arm_a -> arm_ab | amstertime combined | 1 | 164 | 145 | +19 | 0.305837 |
| arm_a -> arm_ab | amstertime combined | 5 | 95 | 109 | -14 | 0.362761 |
| arm_a -> arm_ab | amstertime combined | 10 | 71 | 77 | -6 | 0.681217 |
| arm_a -> arm_ab | amstertime old_to_new | 1 | 85 | 73 | +12 | 0.381573 |
| arm_a -> arm_ab | amstertime old_to_new | 5 | 45 | 56 | -11 | 0.319727 |
| arm_a -> arm_ab | amstertime old_to_new | 10 | 35 | 38 | -3 | 0.815121 |
| arm_a -> arm_ab | amstertime new_to_old | 1 | 79 | 72 | +7 | 0.625504 |
| arm_a -> arm_ab | amstertime new_to_old | 5 | 50 | 53 | -3 | 0.843898 |
| arm_a -> arm_ab | amstertime new_to_old | 10 | 36 | 39 | -3 | 0.817554 |
| arm_ab -> arm_abc | pitts-test combined | 1 | 119 | 76 | +43 | 0.00254282 |
| arm_ab -> arm_abc | pitts-test combined | 5 | 53 | 59 | -6 | 0.6368 |
| arm_ab -> arm_abc | pitts-test combined | 10 | 23 | 46 | -23 | 0.00762052 |
| arm_ab -> arm_abc | msls-val combined | 1 | 9 | 20 | -11 | 0.0614283 |
| arm_ab -> arm_abc | msls-val combined | 5 | 1 | 2 | -1 | 1 |
| arm_ab -> arm_abc | msls-val combined | 10 | 4 | 5 | -1 | 1 |
| arm_ab -> arm_abc | nordland combined | 1 | 2367 | 1412 | +955 | 6.95821e-55 |
| arm_ab -> arm_abc | nordland combined | 5 | 1375 | 822 | +553 | 2.43439e-32 |
| arm_ab -> arm_abc | nordland combined | 10 | 1055 | 622 | +433 | 2.72421e-26 |
| arm_ab -> arm_abc | amstertime combined | 1 | 171 | 182 | -11 | 0.594618 |
| arm_ab -> arm_abc | amstertime combined | 5 | 121 | 91 | +30 | 0.0461451 |
| arm_ab -> arm_abc | amstertime combined | 10 | 102 | 70 | +32 | 0.0178344 |
| arm_ab -> arm_abc | amstertime old_to_new | 1 | 84 | 94 | -10 | 0.500055 |
| arm_ab -> arm_abc | amstertime old_to_new | 5 | 61 | 42 | +19 | 0.0756191 |
| arm_ab -> arm_abc | amstertime old_to_new | 10 | 54 | 34 | +20 | 0.0422106 |
| arm_ab -> arm_abc | amstertime new_to_old | 1 | 87 | 88 | -1 | 1 |
| arm_ab -> arm_abc | amstertime new_to_old | 5 | 60 | 49 | +11 | 0.338185 |
| arm_ab -> arm_abc | amstertime new_to_old | 10 | 48 | 36 | +12 | 0.229864 |
| salad_base -> arm_ab | pitts-test combined | 1 | 88 | 104 | -16 | 0.278982 |
| salad_base -> arm_ab | pitts-test combined | 5 | 58 | 54 | +4 | 0.776965 |
| salad_base -> arm_ab | pitts-test combined | 10 | 40 | 33 | +7 | 0.482789 |
| salad_base -> arm_ab | msls-val combined | 1 | 15 | 14 | +1 | 1 |
| salad_base -> arm_ab | msls-val combined | 5 | 3 | 1 | +2 | 0.625 |
| salad_base -> arm_ab | msls-val combined | 10 | 4 | 1 | +3 | 0.375 |
| salad_base -> arm_ab | nordland combined | 1 | 1682 | 1916 | -234 | 0.000102043 |
| salad_base -> arm_ab | nordland combined | 5 | 989 | 1150 | -161 | 0.00053819 |
| salad_base -> arm_ab | nordland combined | 10 | 745 | 879 | -134 | 0.000959916 |
| salad_base -> arm_ab | amstertime combined | 1 | 179 | 151 | +28 | 0.13708 |
| salad_base -> arm_ab | amstertime combined | 5 | 104 | 107 | -3 | 0.890531 |
| salad_base -> arm_ab | amstertime combined | 10 | 73 | 83 | -10 | 0.471286 |
| salad_base -> arm_ab | amstertime old_to_new | 1 | 89 | 59 | +30 | 0.0168414 |
| salad_base -> arm_ab | amstertime old_to_new | 5 | 46 | 54 | -8 | 0.484118 |
| salad_base -> arm_ab | amstertime old_to_new | 10 | 39 | 37 | +2 | 0.908777 |
| salad_base -> arm_ab | amstertime new_to_old | 1 | 90 | 92 | -2 | 0.940938 |
| salad_base -> arm_ab | amstertime new_to_old | 5 | 58 | 53 | +5 | 0.704379 |
| salad_base -> arm_ab | amstertime new_to_old | 10 | 34 | 46 | -12 | 0.218518 |
| salad_base -> arm_abc | pitts-test combined | 1 | 111 | 84 | +27 | 0.06234 |
| salad_base -> arm_abc | pitts-test combined | 5 | 53 | 55 | -2 | 0.923401 |
| salad_base -> arm_abc | pitts-test combined | 10 | 31 | 47 | -16 | 0.0887824 |
| salad_base -> arm_abc | msls-val combined | 1 | 8 | 18 | -10 | 0.0755187 |
| salad_base -> arm_abc | msls-val combined | 5 | 3 | 2 | +1 | 1 |
| salad_base -> arm_abc | msls-val combined | 10 | 5 | 3 | +2 | 0.726562 |
| salad_base -> arm_abc | nordland combined | 1 | 2263 | 1542 | +721 | 1.16957e-31 |
| salad_base -> arm_abc | nordland combined | 5 | 1303 | 911 | +392 | 7.99747e-17 |
| salad_base -> arm_abc | nordland combined | 10 | 981 | 682 | +299 | 2.35475e-13 |
| salad_base -> arm_abc | amstertime combined | 1 | 182 | 165 | +17 | 0.390412 |
| salad_base -> arm_abc | amstertime combined | 5 | 116 | 89 | +27 | 0.0691221 |
| salad_base -> arm_abc | amstertime combined | 10 | 99 | 77 | +22 | 0.113179 |
| salad_base -> arm_abc | amstertime old_to_new | 1 | 92 | 72 | +20 | 0.137662 |
| salad_base -> arm_abc | amstertime old_to_new | 5 | 57 | 46 | +11 | 0.324479 |
| salad_base -> arm_abc | amstertime old_to_new | 10 | 54 | 32 | +22 | 0.0229826 |
| salad_base -> arm_abc | amstertime new_to_old | 1 | 90 | 93 | -3 | 0.882518 |
| salad_base -> arm_abc | amstertime new_to_old | 5 | 59 | 43 | +16 | 0.137099 |
| salad_base -> arm_abc | amstertime new_to_old | 10 | 45 | 45 | +0 | 1 |

## Incremental R@1 analysis

- salad_base -> arm_a: pitts-test -10; msls-val -9; nordland -405; amstertime +9.
- arm_a -> arm_ab: pitts-test -6; msls-val +10; nordland +171; amstertime +19.
- arm_ab -> arm_abc: pitts-test +43; msls-val -11; nordland +955; amstertime -11.
Single seed; p values uncorrected for multiple comparisons. Nordland sequential queries are correlated. Cluster cosine reduction alone is not proof of removing harmful redundancy; interpret together with retrieval flips. A/B/C changes are conditional on preceding modules and this matched joint-training protocol. No automated test-result-dependent retraining, tuning or stopping.


## Final audited analysis (2026-11-30)

SALAD FT4 三臂正式消融复核（2026-11-30）

07:29:18完成。A、AB、ABC均连续4168步，完整4epoch，每臂250056地点访问；loss/grad有限，末学习率1.2e-5。16组四基准逐查询命中数组与JSON计数一致，模型间query_ids一致，最终权重齐全。无哈希、下载、Pitts-val评测；未重训基线，未按中途测试挑权重。

R@1命中数（括号为相对基线净变化）：
模型         Pitts-test/6816   MSLS/740   Nordland/27592   AmsterTime双向/2462
salad_base   6272               681        21807             1415
A            6262(-10)          672(-9)    21402(-405)       1424(+9)
AB           6256(-16)          682(+1)    21573(-234)       1443(+28)
ABC          6299(+27)          671(-10)   22528(+721)       1432(+17)

ABC相对基线的R@1百分点变化依次+0.3961/-1.3514/+2.6131/+0.6905。Pitts-test为92.4149%，MSLS为90.6757%，Nordland为81.6469%，AmsterTime双向为58.1641%。

A：当前证据不支持在这套强基线协议下稳定提升。四基准中三项R@1下降，AmsterTime仅+9、配对p=.6491。MSLS R@10仍有+8的局部正向记录（p=.0078125，未校正），不能称所有指标均无效。A末端实际残差均值只有0.0825%至0.0988%，AB/ABC中的A约0.0687%至0.0978%，明显低于5%名义上限。这说明残差读出很弱，不等于没有学习或已经证明梯度抢夺；主干优化轨迹也会受A影响。下一步应检查A的梯度/更新量、分支利用率及同权重关闭A的读出，而非直接断言结构或某一超参导致失败。

B：相对A的R@1为-6/+10/+171/+19，具有三个基准的条件改善。对应p=.7183/.06391/.004426/.30584，Nordland帧相关，不把其逐查询p当独立序列稳定性证明。AB相对强基线仍为-16/+1/-234/+28，因此不能把修复A的退化概括成全面超过基线。B两个块的实际残差约3.01%至4.10%，明确参与推理；与A幅度差距很大，但幅度差本身不能证明存在梯度竞争。

C：本轮是0参数正交损失，不是新增跨聚类交互网络。AB/ABC结构、初值和日程相同，仅增加.02*ortho，因此该对照可用于考察这项损失的条件作用。
AB->ABC R@1：
Pitts-test：修复119/误伤76，净+43，p=.002543。
MSLS-val：修复9/误伤20，净-11，p=.06143。
Nordland：修复2367/误伤1412，净+955，逐查询p约6.96e-55，但相邻帧相关。
AmsterTime双向：修复171/误伤182，净-11，p=.5946；两个方向共享物理配对，组合p仅作描述。
Pitts-test R@5/R@10同时-6/-23，不能称所有召回指标提升。Nordland R@5/R@10也有+553/+433，是当前最清晰的正向方向。AmsterTime虽R@1退11，R@5/R@10分别+30/+32。MSLS首位下降11/740=1.4865个百分点，不能轻描淡写为几乎不变。

AB->ABC查询聚类有符号非对角余弦均值：
Pitts .164959 -> .134824
MSLS .125384 -> .095526
Nordland .184009 -> .144769
AmsterTime .142170 -> .116368
四项的非对角平方均值也均下降；去相关确实发生。但MSLS首位召回随之下降，说明相关性降低不必然意味着去除了有害冗余，也不能据此认定原相关性是唯一检索瓶颈。ABC末100步MS均值.236442，ortho均值.051819，实际加权项.001036；数值小不代表梯度影响或最终效果必然小。

完整模型相对基线的R@1配对p：Pitts .06234、MSLS .07552、Nordland约1.17e-31、AmsterTime .39041。Pitts的正向增量未达到未校正.05门槛；不要将C相对AB的p替换成完整模型相对基线的p。全部为seed42、未校正多重比较；不宣称多种子稳定。

效率：A/AB/ABC训练分别99.60/106.44/88.03分钟；可训练参数31.000M/32.181M/32.181M；峰值5.32/5.80/5.80GiB。FP32共享GPU测得26.71/27.18/19.52ms，AB与ABC推理运算完全一致，不能把耗时差解释成正交正则使网络提速。训练速度差也不能直接作算法加速证据。

评测口径：Nordland使用本地Patch-NetVLAD镜像给定的伪UTM25m标签（约±10帧），不是SALAD论文VPR-Bench的预存GT，不直接对比论文76.0。AmsterTime从官方CSV配对，分别报告old->new/new->old，并合计2462次方向查询；没有自造真值。Pitts-test和MSLS使用原生加载器及原基线命中数组。

结论：C有明确去相关和Pitts/Nordland条件收益，值得保留；B有局部正向证据；A仍是当前最应优先诊断的工作点。本轮没有达到基线->A->AB->ABC全面逐级提升，不能据此宣称三个模块都已稳定成立。保存全部正负证据，不自动追加训练、调参、改种子或新增测试选择。下一轮若继续，应先固定协议诊断A为何实际响应弱，再单因素验证C权重与MSLS取舍；本次复核没有执行这些新实验。

