# Unfreeze BoQ v1

DINOv2完全冻结；每臂从官方BoQ副本开始协同微调，seed42、2000步、warmup100。

| Model | 可训练参数(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | ΔBoQ总命中 |
|---|---:|---|---|---|---:|
| baseline | 0.0 | 7264/7608 (95.4784%) | 6385/6816 (93.6766%) | 694/740 (93.7838%) | 0 |
| arm_boq_ft | 8.62608 | 7264/7608 (95.4784%) | 6367/6816 (93.4126%) | 695/740 (93.9189%) | -17 |
| arm_boq_a | 9.855778 | 7267/7608 (95.5179%) | 6366/6816 (93.3979%) | 694/740 (93.7838%) | -16 |
| arm_boq_ab | skipped | skipped | skipped | skipped | skipped |
| arm_boq_ab_loss | skipped | skipped | skipped | skipped | skipped |

三集净命中之和不代表统一准确率。

## R@1/5/10

| Model | Dataset | 命中@1/5/10 | 百分比@1/5/10 |
|---|---|---|---|
| baseline | pitts-val | [7264, 7546, 7582] | [95.4784, 99.1851, 99.6583] |
| baseline | pitts-test | [6385, 6613, 6673] | [93.6766, 97.0217, 97.902] |
| baseline | msls-val | [694, 715, 718] | [93.7838, 96.6216, 97.027] |
| arm_boq_ft | pitts-val | [7264, 7549, 7579] | [95.4784, 99.2245, 99.6188] |
| arm_boq_ft | pitts-test | [6367, 6603, 6664] | [93.4126, 96.875, 97.77] |
| arm_boq_ft | msls-val | [695, 714, 717] | [93.9189, 96.4865, 96.8919] |
| arm_boq_a | pitts-val | [7267, 7548, 7579] | [95.5179, 99.2114, 99.6188] |
| arm_boq_a | pitts-test | [6366, 6601, 6664] | [93.3979, 96.8457, 97.77] |
| arm_boq_a | msls-val | [694, 714, 717] | [93.7838, 96.4865, 96.8919] |

## 配对翻盘

| 参考→候选 | Dataset | wins | losses | net | 精确双侧p |
|---|---|---:|---:|---:|---:|
| baseline→arm_boq_ft | pitts-val | 18 | 18 | +0 | 1 |
| baseline→arm_boq_ft | pitts-test | 8 | 26 | -18 | 0.00293506 |
| baseline→arm_boq_ft | msls-val | 1 | 0 | +1 | 1 |
| baseline→arm_boq_a | pitts-val | 22 | 19 | +3 | 0.755229 |
| baseline→arm_boq_a | pitts-test | 10 | 29 | -19 | 0.00337785 |
| baseline→arm_boq_a | msls-val | 1 | 1 | +0 | 1 |
| arm_boq_ft→arm_boq_a | pitts-val | 6 | 3 | +3 | 0.507812 |
| arm_boq_ft→arm_boq_a | pitts-test | 4 | 5 | -1 | 1 |
| arm_boq_ft→arm_boq_a | msls-val | 0 | 1 | -1 | 1 |

## 活跃度与BoQ漂移（仅记录）

| Model | Step | descriptor L2均值 | BoQ参数相对L2变化 | 残差占比均值 |
|---|---:|---:|---:|---|
| arm_boq_ft | 200 | 0.123812 | 0.00135517 | 无新增模块 |
| arm_boq_ft | 2000 | 0.130855 | 0.00275237 | 无新增模块 |
| arm_boq_a | 200 | 0.127478 | 0.00132769 | a=0.009114 |
| arm_boq_a | 2000 | 0.130411 | 0.00270566 | a=0.006500 |

## 协议

DINO及冻结教师BoQ.requires_grad=False且grad=None。每个学生BoQ全部requires_grad=True，含proj_c/两BoQBlock/fc；lr1e-5/wd1e-4。A/B为lr2e-4/wd1e-3，rho均.05。
学生BoQ与教师不共享参数存储，各臂从头开始。两个AB臂网络和初值逐元素一致，视角和地点序列相同。没有QCM和SMA。
全部seed42，2000步，warmup100+余弦到0，clip1，BF16/FP16，实时280训练16x4，4图分块64图共同损失，严格仅评测末步322三集。
基础损失MS+.02平方L2锚定，MS过滤50m。最后一臂新增.5*ReLU(.10+hardNegative-hardPositive)，margin过滤25m，死区零梯度仅指附加项。
教师描述子来自独立冻结官方模型的同批图像。所有文件/权重/源码/历史目录及tensor哈希均跳过，仍做直接张量一致性和梯度校验。官方3x3 proj_c保持结构。
第200和2000步FP32活跃度只记录不中断，BoQ漂移为全部学生聚合器参数相对初始官方参数的整体L2比值。
基线复用已验证7264/6385/694及原始hits。单种子实验，不按公开集选步数或种子；p值未校正多重比较。

## Final disposition: stopped by user

Only arm_boq_ft and arm_boq_a completed 2000 steps and all three 322 evaluations. arm_boq_ab stopped at last logged step 1044; its partial logs and checkpoint are retained and excluded from final results. arm_boq_ab_loss skipped. No further training or evaluation will run. AB activity above is partial diagnostic information only.

R@1 net changes versus frozen BoQ: FT 0/-18/+1; FT+A +3/-19/0. A versus FT: +3/-1/-1. A did not recover the Pitts-test degradation. This configuration does not establish a general retrieval benefit from BoQ unfreezing; B and margin-loss effects remain untested. Single-seed paired p-values are uncorrected for multiple comparisons.
