# 第三章 难例排序的正确匹配保护

仅新增一组跨层加难例排序加保护。两个跨层对照来自已封存的同一次四格实验，训练配置、数据日程、初始化、冻结范围与 CPU 检索后端保持一致。仍只训练补充分支。使用 GSV 训练图库中 Warm 分差在 (0, 0.05] 的正确匹配，超过 0.001 的分差下滑施加单侧 hinge，权重 1；已有难例排序项不改。候选始终为已封存的 Warm 最强正例和安全负例，不用验证集挖矿或选阈值。

报告对原损失和原排序的逐查询差异，分别看旧纠错是否保留、旧退化是否恢复；完整报告 280 和 322。保护探索门槛要求 322 两套数据集上保留所有原纠错、合计退化减少，且对原排序 Pitts 净增、MSLS 不降；同时单列相对原损失是否也达到 Pitts 净增、MSLS 不降。两个门槛都不是独立泛化证据。

入口为 CUDA_VISIBLE_DEVICES=1 /home/wt/.conda/envs/VPR/bin/python -u scripts/chapter3_hard_rank_protection.py --run 。中断后使用 --resume。要求物理 GPU1 功耗上限 250 W，持原实验共享锁。输出目录 logs/chapter3_hard_rank_protection_v1。
