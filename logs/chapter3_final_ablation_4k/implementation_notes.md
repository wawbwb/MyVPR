# Chapter3 final ablation 4k 实施说明

四臂arm_a、arm_b、arm_ab、arm_ab_loss依次从头训练4000步，全部seed42。仅最终权重评测322三集，无280评测。每个臂独立单阶段。A与B直接复用modular reuse v3的原结构和forward方法，未实例化QCM，所有c参数不存在。
A=1229698，B=148320，AB和AB_loss均1378018参数。两AB臂初值逐元素严格相同，公共模块在四臂间初值一致。
全量实时GSV62514地点，4000步每步随机16地点×4图，地点序列由np.default_rng(42)生成；每步每地点视角种子SeedSequence(42,step,place)。前2000地点日程与v3逐项一致，各臂使用同一完整日程。无特征缓存训练。
AdamW(lr2e-4,wd.001)，warmup200，step>200后.5*(1+cos(pi*(step-200)/3800))，最终lr0，clip1，BF16或FP16autocast。4图分块、64图共同MS损失、单反向单更新。
L1为MS+.05anchor平方L2，MS过滤GPS>=50m。仅arm_ab_loss使用L2=L1+.5*mean(relu(.1+negmax-posmin))，margin过滤GPS>=25m且锚点必须有合法正负样本。新增项死区严格零梯度，其他损失仍正常计算。
训练前280和322随机batch四臂fp32与官方误差<1e-5；前三步所有开启参数梯度非空且有限，冻结官方grad=None，第二步活跃weight层梯度非零。快检丢弃权重。
第200及4000步在同批64图上用FP32记录各模块残差相对范数与描述子L2均值/最大值，诊断不设置停止阈值。
官方原DINO/BoQ/proj_c冻结，权重严格加载后直接逐张量比较。全部文件/源码/权重/历史/tensor SHA256校验跳过。复用已验证baseline的7264/6385/694及完整hits，不重跑基线特征。官方共享GPU延迟仅作为补充记录，不作严格速度排序。
最终报告覆盖四臂R@1/5/10绝对命中和百分比、参数量及BoQ→A→AB→AB_loss、BoQ→B→AB的配对修复误伤与双侧精确检验。固定单种子，报告多重比较与统计解释边界。未做公开集中途选权重。
