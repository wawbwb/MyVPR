# Unfreeze BoQ v1 实施说明

四臂按arm_boq_ft、arm_boq_a、arm_boq_ab、arm_boq_ab_loss执行，全部seed42，同一2000步实时280图像和视角序列。前2000地点日程与modular reuse v3完全一致，每步16地点x4图。严格仅最终2000步322三集评测。

教师是一份冻结官方DINO+BoQ，全部requires_grad=False、eval，训练前后逐张量一致。学生不注册DINO，每次前向用教师DINO全部no_grad抽取L8/L10/L12，因此model.train()不会切换DINO模式。模型中仅独立deepcopy BoQ及新增A/B可训练，无参数存储共享。学生BoQ含proj_c、两个完整BoQBlock、fc，共8626080参数，实际约8.626M。
A=1229698，B=148320，半径均改为.05，结构与前轮相同。仅FT参数8626080，+A为9855778，+AB为10004098。AB与AB_loss初值逐元素完全一致，BoQ所有臂相同官方起点。每臂从头加载，不接续上个臂权重。

AdamW分组BoQ lr1e-5/wd1e-4，新增模块lr2e-4/wd1e-3，各组同一warmup100和余弦到0，2000步，globalclip1，BF16或FP16autocast。两个LR都乘当前调度比例，gamma不存在，无QCM/SMA。4图分块、64图共同检索损失，单反向单更新，梯度重计算省显存。
L1=GPS50m过滤MS+.02*mean平方L2距离，参考是独立教师的同批图像描述子。仅最后臂L2再加.5*mean(ReLU(.1+hardNegative-hardPositive))，margin GPS25m，有效锚点需有正有负，死区仅指附加项。
训练前三步使用上述差异化优化器，检查各学生BoQ和A/B参数梯度非空有限，教师包括DINO全部grad=None。280/322随机batch FP32零起点要求<1e-5。快检丢弃。
200和2000步日志只记录不中断，FP32 descriptor L2、A/B残差relative norm、全部学生BoQ参数对初始教师聚合器参数整体相对L2漂移，统计不是模块单独贡献。冻结教师不随学生更新。
完全跳过文件/源码/权重/历史及tensor哈希。原官方入口verify_download仅在本轮加载时替换为manifest来源字段读取，保留原严格state加载及逐张量相等，历史源码不改写。共享基线复用7264/6385/694及原查询hits，不重复提取。

汇总报告列每臂总可训练参数，BoQ冻结→FT→+A→+AB→+margin逐查询修复误伤及双侧精确检验，完整R@1/5/10计数与百分比。单种子固定，不依据公开集挑种子或中间权重。与前轮同时改变BoQ冻结、模块半径和锚定，跨轮对比不单独识别BoQ解冻效应；本轮独立FT控制臂用于分离新增模块收益。
