# 第三章 跨深度补充与残差注入四组实验

本轮只检验第三章已有末层锚定方法，不重写封存结果，不更换 DINOv2-BoQ，不加入其他模型。四格均使用同一封存 Warm、相同低秩补充分支、初值、地点顺序、步数与检索流程。

| 输入 | 共享限幅 | 分支限幅 |
|---|---|---|
| 补充支路重复 L12 | last_shared | last_split |
| 补充支路使用 L8/L10 | cross_shared | cross_split |

旧式相加限幅保持原实现。新式用 a=tanh(anchor)、s=0.25*tanh(complement)，归一化残差为 a+s−a*abs(s)。对 s 的正负方向分别向 +1 或 −1 移动 |s| 的比例，因此总上界保持逐位置相对 L2 ≤ 0.025，s=0 时保持原 Warm 输出。0.25 预先固定；这里不重新分配主路预算，以免四格从不同描述子开始。s=0 使用 PyTorch 的 abs 次梯度；非零 s 同向接近饱和时仍可能受剩余空间限制。

主对比 cross_split 对 last_split（跨深度证据），以及 cross_split 对 cross_shared（注入方式证据）。同时报告另两组简单效应和计数交互项。预设探索门槛：两个主对比各自在 Pitts30k-val 322 净纠错为正，MSLS-val 322 不下降。也报告 280、R@1/5/10/20、成对纠错与退化。训练日志记录锚响应绝对值≥3的比例、补充分支相对 anchor-only 的残差差异。旧评测诊断中的合并 raw 仅是原始响应参考；split 不对合并 raw 执行 tanh。

训练使用原始 GSV 固定日程，种子 42，四组各做 8 步烟测并弃掉更新，随后各正式训练 2048 步。只看最终检查点，不自动扩展种子、尺寸或预算。Pitts/MSLS 是已用于开发的验证集；这个实验只作探索筛选，即使两个对比过线，也需要独立数据和配对种子确认。

训练机项目根目录运行：

```bash
bash scripts/run_chapter3_injection.sh all
```

启动器先跑 CPU 测试，再用项目共享锁、物理 GPU1 和连续三次空闲检查。输出在 logs/chapter3_injection_v2，最终汇总为 train_aggregate/summary.json。再次调用只续跑同合同输出。旧 Warm、对照报告、参考 PDF、权重和结果均不属于本次代码同步。
