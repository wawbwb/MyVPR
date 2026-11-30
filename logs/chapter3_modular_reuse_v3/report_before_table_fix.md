# Modular reuse v3

| Model | Params(M) | Latency fp32 ms | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | ΔBoQ总命中 |
|---|---:|---:|---|---|---|---:|

pitts-val baseline→p1_a，修复9，误伤5，净增4，p=0.42395。

pitts-test baseline→p1_a，修复5，误伤4，净增1，p=1。

msls-val baseline→p1_a，修复1，误伤1，净增0，p=1。

pitts-val baseline→p1_b，修复3，误伤3，净增0，p=1。

pitts-val p1_a→p1_b，修复3，误伤7，净增-4，p=0.34375。

pitts-test baseline→p1_b，修复7，误伤3，净增4，p=0.34375。

pitts-test p1_a→p1_b，修复4，误伤1，净增3，p=0.375。

msls-val baseline→p1_b，修复0，误伤0，净增0，p=1。

msls-val p1_a→p1_b，修复1，误伤1，净增0，p=1。

pitts-val baseline→p1_ac，修复9，误伤4，净增5，p=0.266846。

pitts-val p1_b→p1_ac，修复7，误伤2，净增5，p=0.179688。

pitts-test baseline→p1_ac，修复4，误伤6，净增-2，p=0.753906。

pitts-test p1_b→p1_ac，修复1，误伤7，净增-6，p=0.0703125。

msls-val baseline→p1_ac，修复1，误伤1，净增0，p=1。

msls-val p1_b→p1_ac，修复1，误伤1，净增0，p=1。

pitts-val baseline→p1_abc，修复10，误伤5，净增5，p=0.301758。

pitts-val p1_ac→p1_abc，修复3，误伤3，净增0，p=1。

pitts-test baseline→p1_abc，修复6，误伤6，净增0，p=1。

pitts-test p1_ac→p1_abc，修复2，误伤0，净增2，p=0.5。

msls-val baseline→p1_abc，修复1，误伤1，净增0，p=1。

msls-val p1_ac→p1_abc，修复0，误伤0，净增0，p=1。

pitts-val baseline→p2_ac_loss，修复11，误伤4，净增7，p=0.118469。

pitts-val p1_abc→p2_ac_loss，修复4，误伤2，净增2，p=0.6875。

pitts-val p1_ac→p2_ac_loss，修复3，误伤1，净增2，p=0.625。

pitts-test baseline→p2_ac_loss，修复5，误伤7，净增-2，p=0.774414。

pitts-test p1_abc→p2_ac_loss，修复2，误伤4，净增-2，p=0.6875。

pitts-test p1_ac→p2_ac_loss，修复2，误伤2，净增0，p=1。

msls-val baseline→p2_ac_loss，修复1，误伤0，净增1，p=1。

msls-val p1_abc→p2_ac_loss，修复1，误伤0，净增1，p=1。

msls-val p1_ac→p2_ac_loss，修复1，误伤0，净增1，p=1。

P1四臂使用L_MS+.05anchor，P2 AC使用同初值、同批次并增加.5margin。MS负例过滤50m，margin负例过滤25m。所有模块半径.025，无骨干适配器。
Anchor主路仅L12，ConditionalComplement保留三层输入。官方proj_c为3x3，保持冻结，在其输出后加EMA-Res。
第200步活跃度仅记录。延迟为共享GPU实测，受其他任务影响。所有臂seed42、2000步、实时280训练、仅322评测。所有文件及权重哈希均跳过。
