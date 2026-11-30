# Modular reuse v3 实施口径

五臂按p1_a、p1_b、p1_ac、p1_abc、p2_ac_loss依次从头训练2000步并评测322三集，seed42。两个方案各臂均单阶段，方案间不传递已训练权重。

A直接复用CleanCRG所保留的完整版AnchoredConditionalNeck原始主路+ConditionalComplement。三份主路LN/投影仅使用L12，条件补充使用L8/L10/L12，dim128/rank32，输出raw合并后统一.025 RMS-Tanh，参数1229698。保留内部非零初始化卷积，三个最终up为零。DINO全部no_grad，导出官方raw patch特征；模块内部LN执行特征对齐。没有SMA。
官方proj_c实际为3x3/768->384，保持原实现和权重，EMA-Res接在其后。16组每组24通道，轴向1x1在宽/高门控共享同份参数，GroupNorm(1,24)，局部DW3x3，末up384->384为零，.025注入，参数148320。
QCM两个独立模块沿用v2，每块54144，共108288，rho=.025。
参数p1_ac=p2_ac_loss=1337986，p1_abc=1486306。

L1=MS+.05anchor。现有MS过滤GPS>=50m，矿工极值先排除歧义负例。
L2在L1上加.5*relu(.1+maxNegative-minPositive)，新增项独立采用GPS>=25m有效负例，均值仅覆盖有正有负的锚点。无有效负例返回z.sum()*0。严格零梯度仅指新增margin项，MS和anchor仍按各自目标求导。
p1_ac/p2_ac_loss初值逐张量精确一致，两者同地点日程、同逐步图像采样、相同数据加载器与优化器，只有损失有差异。每步图像抽样通过SeedSequence(42,step,place)可复现，不调用MatchedPlaces中的SHA种子实现。与v1/v2保持同样的全量实时280/16x4/2000步协议，具体视角RNG算法本轮统一。
4图分块、64图联合损失，checkpoint仅减少激活占用，单反向单更新。AMP BF16，否则FP16。warmup100，余弦到0，lr2e-4/wd.001/clip1。无模型EMA权重跟踪，EMA-Res名称仅表示结构。

不计算任何文件/权重/tensor哈希。冻结官方checkpoint仍严格加载，直接逐张量等值比较。原verify_download哈希扫描仅在本轮加载入口中跳过，保留manifest commit与URL核对，历史源文件不改。训练前后官方requires_grad=False，grad=None。基线复用已验证7264/6385/694及原始hits，本轮单独计时latency。
五臂280/322 FP32零起点maxabs<1e-5；三步真实损失梯度非空有限，第二步权重非零。独立测试margin死区严格0值0梯度，无合法负例有限。200步FP32活跃度仅记录。
完整报告含R@1/5/10、参数、延迟、相对BoQ及相邻臂修复误伤，另直接比较p2_ac_loss与p1_ac。

“恢复历史全正结构”指恢复结构，不保证随机初始化单阶段训练重现历史分阶段收益。所有效果以固定末步公开集指标为准，不设效果提前停止门槛。
