# Chapter3 final ablation 4k

seed42固定；四臂同一4000步实时图像序列，warmup200后余弦到0，仅评测4000步权重。

| Model | Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | ΔBoQ总命中 |
|---|---:|---|---|---|---:|
| baseline | 0.0 | 7264/7608 (95.4784%) | 6385/6816 (93.6766%) | 694/740 (93.7838%) | 0 |
| arm_a | 1.229698 | 7266/7608 (95.5047%) | 6387/6816 (93.7060%) | 694/740 (93.7838%) | 4 |
| arm_b | 0.14832 | 7264/7608 (95.4784%) | 6387/6816 (93.7060%) | 694/740 (93.7838%) | 2 |
| arm_ab | 1.378018 | 7267/7608 (95.5179%) | 6383/6816 (93.6473%) | 695/740 (93.9189%) | 2 |
| arm_ab_loss | 1.378018 | 7269/7608 (95.5442%) | 6382/6816 (93.6326%) | 695/740 (93.9189%) | 3 |

总命中差为三个不同人口集合计数之和，不是统一准确率。

## R@1 / R@5 / R@10

| Model | Dataset | 命中@1/5/10 | 百分比@1/5/10 |
|---|---|---|---|
| baseline | pitts-val | [7264, 7546, 7582] | [95.4784, 99.1851, 99.6583] |
| baseline | pitts-test | [6385, 6613, 6673] | [93.6766, 97.0217, 97.902] |
| baseline | msls-val | [694, 715, 718] | [93.7838, 96.6216, 97.027] |
| arm_a | pitts-val | [7266, 7546, 7581] | [95.5047, 99.1851, 99.6451] |
| arm_a | pitts-test | [6387, 6613, 6672] | [93.706, 97.0217, 97.8873] |
| arm_a | msls-val | [694, 714, 718] | [93.7838, 96.4865, 97.027] |
| arm_b | pitts-val | [7264, 7546, 7581] | [95.4784, 99.1851, 99.6451] |
| arm_b | pitts-test | [6387, 6614, 6673] | [93.706, 97.0364, 97.902] |
| arm_b | msls-val | [694, 716, 718] | [93.7838, 96.7568, 97.027] |
| arm_ab | pitts-val | [7267, 7547, 7581] | [95.5179, 99.1982, 99.6451] |
| arm_ab | pitts-test | [6383, 6612, 6669] | [93.6473, 97.007, 97.8433] |
| arm_ab | msls-val | [695, 714, 718] | [93.9189, 96.4865, 97.027] |
| arm_ab_loss | pitts-val | [7269, 7547, 7582] | [95.5442, 99.1982, 99.6583] |
| arm_ab_loss | pitts-test | [6382, 6611, 6670] | [93.6326, 96.9924, 97.858] |
| arm_ab_loss | msls-val | [695, 714, 718] | [93.9189, 96.4865, 97.027] |

## 逐查询首位修复与误伤

| 参考→候选 | Dataset | wins | losses | net | 精确双侧p |
|---|---|---:|---:|---:|---:|
| baseline→arm_a | pitts-val | 8 | 6 | +2 | 0.790527 |
| baseline→arm_a | pitts-test | 7 | 5 | +2 | 0.774414 |
| baseline→arm_a | msls-val | 1 | 1 | +0 | 1 |
| baseline→arm_b | pitts-val | 4 | 4 | +0 | 1 |
| baseline→arm_b | pitts-test | 5 | 3 | +2 | 0.726562 |
| baseline→arm_b | msls-val | 1 | 1 | +0 | 1 |
| baseline→arm_ab | pitts-val | 9 | 6 | +3 | 0.607239 |
| baseline→arm_ab | pitts-test | 7 | 9 | -2 | 0.803619 |
| baseline→arm_ab | msls-val | 1 | 0 | +1 | 1 |
| baseline→arm_ab_loss | pitts-val | 12 | 7 | +5 | 0.359283 |
| baseline→arm_ab_loss | pitts-test | 7 | 10 | -3 | 0.629059 |
| baseline→arm_ab_loss | msls-val | 1 | 0 | +1 | 1 |
| arm_a→arm_ab | pitts-val | 2 | 1 | +1 | 1 |
| arm_a→arm_ab | pitts-test | 1 | 5 | -4 | 0.21875 |
| arm_a→arm_ab | msls-val | 1 | 0 | +1 | 1 |
| arm_b→arm_ab | pitts-val | 5 | 2 | +3 | 0.453125 |
| arm_b→arm_ab | pitts-test | 4 | 8 | -4 | 0.387695 |
| arm_b→arm_ab | msls-val | 1 | 0 | +1 | 1 |
| arm_ab→arm_ab_loss | pitts-val | 4 | 2 | +2 | 0.6875 |
| arm_ab→arm_ab_loss | pitts-test | 3 | 4 | -1 | 1 |
| arm_ab→arm_ab_loss | msls-val | 0 | 0 | +0 | 1 |

## 活跃度（仅记录）

| Model | Step | FP32 descriptor L2均值 | 模块相对残差均值 |
|---|---:|---:|---|
| arm_a | 200 | 0.033348 | a=0.014879 |
| arm_a | 4000 | 0.034934 | a=0.015457 |
| arm_b | 200 | 0.008966 | b=0.006843 |
| arm_b | 4000 | 0.027892 | b=0.018595 |
| arm_ab | 200 | 0.034869 | a=0.012842, b=0.005402 |
| arm_ab | 4000 | 0.041829 | a=0.012215, b=0.014575 |
| arm_ab_loss | 200 | 0.050086 | a=0.020694, b=0.005584 |
| arm_ab_loss | 4000 | 0.059487 | a=0.019176, b=0.016357 |

## 协议与解释边界

A/B结构沿用modular reuse v3，rho均为.025。完全移除QCM，无DINO内部适配器。官方DINO和BoQ参数冻结且grad为空，保留官方3x3 proj_c。
四臂seed42，4000步共用同一随机地点及逐步视角序列，16地点×4视角，实时280图像，AMP bf16/fp16，lr2e-4，wd.001，warmup200，clip1。
arm_ab和arm_ab_loss网络及初值逐元素一致。后者仅增加.5*relu(.10+hardNegative-hardPositive)，该附加项死区梯度严格为零。MS采用50m过滤，新增margin采用25m。
基线复用已验证的7264/6385/694及完整原始查询结果。全部文件/权重/tensor哈希均跳过，直接逐张量核对冻结状态与共同初值。
全部为一个固定种子，各配对p未校正多重比较。第200及4000步活跃度仅记录，无效果停止门槛，无中途公开集挑权重。
单图延迟另见各臂latency.json。共享GPU分时测量不能用于严格速度排序。

## 最终计数增量

- arm_a 对BoQ的三集R@1命中差依次为 [2, 2, 0]。
- arm_b 对BoQ的三集R@1命中差依次为 [0, 2, 0]。
- arm_ab 对BoQ的三集R@1命中差依次为 [3, -2, 1]。
- arm_ab_loss 对BoQ的三集R@1命中差依次为 [5, -3, 1]。
- arm_a→arm_ab 的三集净变化为 [1, -4, 1]。
- arm_b→arm_ab 的三集净变化为 [3, -4, 1]。
- arm_ab→arm_ab_loss 的三集净变化为 [2, -1, 0]。
