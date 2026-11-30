"""Analyze completed fixed-checkpoint results without rerunning public data."""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1]/'logs/chapter3_light_abc_v1'


def main():
    acceptance = json.loads((OUT/'acceptance.json').read_text(encoding='utf-8'))
    assert acceptance['completed']
    trace = [json.loads(x) for x in (OUT/'train.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [x['step'] for x in trace] == list(range(1, 1537))
    readonly = json.loads((OUT/'readonly_audit.json').read_text(encoding='utf-8'))
    frozen = json.loads((OUT/'frozen_hash.json').read_text(encoding='utf-8'))
    assert readonly['passed'] and frozen['before'] == frozen['after']
    diagnostic = json.loads((OUT/'gsv_diagnostics.json').read_text(encoding='utf-8'))
    data = {}; flips = {}; training = {}
    lines = ['# Lightweight ABC v1：最终结果与原因分析', '',
             '结论：工程目标实现，跨域性能与严格累加收益未实现。本轮不能定稿为有效的完整ABC；不能用某个公开数据集或某个种子的最好结果替代完整结论。', '',
             '五个训练臂各1536步完成；六组公开评测和两组GSV留出评测齐全。官方权重哈希一致，历史缓存及封存目录只读检查通过。训练总步耗时约26.5分钟，总可训练参数287,723。', '',
             '## 322主尺度：种子42在线末步', '',
             '表内为R@1%，括号内为相对同条件BoQ的正确查询数变化。', '',
             '| 模型 | Pitts-val /7608 | Pitts-test /6816 | MSLS-val /740 |', '|---|---:|---:|---:|']
    for size in (322, 280):
        records = {ds: json.loads((OUT/'evaluation'/f'{ds}_{size}.json').read_text(encoding='utf-8')) for ds in ('pitts-val', 'pitts-test', 'msls-val')}
        if size == 280:
            lines += ['', '## 280辅助尺度：种子42在线末步', '', '| 模型 | Pitts-val /7608 | Pitts-test /6816 | MSLS-val /740 |', '|---|---:|---:|---:|']
        for arm, label in [('boq', 'BoQ'), ('a42', 'A'), ('ab42', 'A+B'), ('abc42', 'A+B+C')]:
            cells = []
            for ds, item in records.items():
                r = item['results']; delta = r[arm]['counts'][0]-r['boq']['counts'][0]
                cells.append(f"{r[arm]['recall'][0]:.4f} ({delta:+d})")
            lines.append('| '+label+' | '+' | '.join(cells)+' |')
        for ds, item in records.items():
            path = OUT/'evaluation'/f'{ds}_{size}.npz'
            with np.load(path) as npz:
                ab = npz['ab42_hits']; abc = npz['abc42_hits']
                damage = ab[:, 0] & ~abc[:, 0]; gains = ~ab[:, 0] & abc[:, 0]
                def buckets(mask, hit):
                    return dict(rank2_5=int((mask & hit[:, 1]).sum()),
                                rank6_10=int((mask & ~hit[:, 1] & hit[:, 2]).sum()),
                                rank11_20=int((mask & ~hit[:, 2] & hit[:, 3]).sum()),
                                outside20=int((mask & ~hit[:, 3]).sum()))
                flips[f'{ds}_{size}'] = dict(damage=int(damage.sum()), gains=int(gains.sum()),
                    damaged_positive_destination=buckets(damage, abc), repaired_positive_source=buckets(gains, ab))
            data[f'{ds}_{size}'] = {}
            for suffix in ('', '_ema'):
                r = item['results']; values = np.asarray([r[f'abc{seed}{suffix}']['counts'][0] for seed in (42, 43, 44)])
                n = r['boq']['queries']; base = r['boq']['counts'][0]
                data[f'{ds}_{size}'][suffix or 'online'] = dict(counts=values.tolist(),
                    mean_delta_queries=float(values.mean()-base), mean_delta_pp=float((values.mean()-base)*100/n),
                    std_r1_pp=float(values.std(ddof=1)*100/n))
    lines += ['', '## 完整ABC三种子：相对BoQ的平均净查询数变化', '',
              '| 尺度 | 数据集 | 在线末步（42/43/44） | 在线平均净变化 | EMA平均净变化 |', '|---|---|---|---:|---:|']
    for key, values in data.items():
        ds, size = key.rsplit('_', 1); online = values['online']; ema = values['_ema']
        lines.append(f"| {size} | {ds} | {online['counts']} | {online['mean_delta_queries']:+.3f} | {ema['mean_delta_queries']:+.3f} |")
    lines += ['', '322三种子在三个公开集的完整ABC均低于BoQ。Pitts-test在线平均下降18.67条，约0.274个百分点；EMA平均下降20.33条，未修复退化。280的MSLS在线三种子均增加1–3条，但EMA并非全部超过基线，且其他集合未形成稳健收益。', '',
              '## A、B、C的证据边界', '',
              '- A：322 Pitts-val净增7条，但Pitts-test净减2条，MSLS持平；280 Pitts-test净增3条，另外两集下降。属于有限局部收益，不能认定跨域稳定有效。',
              '- B：322相对A仅MSLS净增1条；280相对A在MSLS净增1条、两Pitts下降。并非没有训练到：门控有明显变化，但新增检索收益尚不充分。',
              '- C：322 ABC相对AB，种子42依次净减15、16、3条；280 MSLS净增5条，但Pitts-test净减18条。当前C引入的训练组合不成立。',
              '- 以上比较来自独立训练臂，ABC中A/B也接受C主损失；不能直接把全部差异归因于C的某个子分支，也不能把本轮新轻量A/B的结果反推为历史结构无效。', '',
              '## 逐查询翻盘：主要是前几名重排', '',
              '322 Pitts-test的AB→ABC（种子42）修复39条、损伤55条，净减16条。损伤中50条正例落到2–5名，4条到6–10名，1条到11–20名，没有跌出前20。AB的R@20正确数6714，ABC为6720，说明较深候选覆盖有小幅改善，但首位判别退化。',
              '280 Pitts-test损伤54条，全部落到2–5名，修复36条，净减18条。不能将此简单描述为所有特征完全崩溃。',
              '322 Pitts-test的AB→ABC精确双侧成对检验p=0.121；种子42的BoQ→ABC为p=0.085。不能称这些单项比较已达到p<0.05。三种子同向退化提示当前配置有系统性问题，但三次运行共用查询，不是三套独立测试样本。', '',
              '## 训练目标与结构诊断', '',
              'GSV留出诊断只读取原有L10/L12缓存与固定末步在线权重，不新增训练，不重复公开集模型选择。512张图来自128个未训练地点。']
    last = trace[-128:]
    for arm in ('ab42', 'abc42', 'abc43', 'abc44'):
        keys = trace[-1]['arms'][arm]
        training[arm] = {key: float(np.mean([row['arms'][arm][key] for row in last])) for key in keys}
        training[arm]['protect_nonzero_batch_fraction'] = float(np.mean([row['arms'][arm].get('protect', 0) > 0 for row in last]))
    d = diagnostic['grids']['23']['abc42']
    lines += ['',
              f"1. **C的0.15不是15%范数上界。** 实测322原生网格下种子42的两个块查询改变量范数分别约为原查询的{d['query0_relative_shift']['mean']*100:.2f}%和{d['query1_relative_shift']['mean']*100:.2f}%；三种子约66%–71%。q_adapt_up可放大输出，因此乘0.15仍可形成大幅改写。",
              f"2. **C读出偏移远大于前级注入。** 同一ABC模型内，AB分支相对BoQ的平均余弦距离为{d['ab_vs_boq_cosine_distance']['mean']:.6f}；ABC相对自身AB为{d['abc_vs_own_ab_cosine_distance']['mean']:.6f}，相对BoQ为{d['abc_vs_boq_cosine_distance']['mean']:.6f}。B的2%界仅作用于特征残差，不能约束后续C查询扰动。",
              f"3. **所谓不退化并不等于保持原间隔。** 后128步abc42保护项均值约{training['abc42']['protect']:.8f}，仅{training['abc42']['protect_nonzero_batch_fraction']*100:.2f}%批次非零，加权贡献约{.2*training['abc42']['protect']:.8f}。例如参考间隔0.30、当前0.05时，ReLU(min(0.30,0.04)-0.05)=0，即明显缩小的间隔不受惩罚。批内且只保护原本正间隔样本，也不能保证跨域全库不退化。",
              f"4. **C改善训练目标，未转化为检索泛化。** 后128步单独AB的检索目标均值{training['ab42']['loss']:.6f}；ABC中的AB分支{training['abc42']['ab']:.6f}、C分支{training['abc42']['abc']:.6f}。这支持C更容易降低训练损失、联合训练与AB存在竞争的解释，但批次不同，首尾窗口也不能作为严格因果对照。",
              f"5. **B已学到强空间选择，但没有充分独立收益。** 322 GSV留出上ab42门控均值为{diagnostic['grids']['23']['ab42']['gate_mean_per_image']['mean']:.4f}，约{diagnostic['grids']['23']['ab42']['gate_gt_1point9_fraction']['mean']*100:.2f}%位置大于1.9，约{diagnostic['grids']['23']['ab42']['gate_lt_point1_fraction']['mean']*100:.2f}%小于0.1。不能据此断言它已识别建筑/天空/动态物体；需额外语义或稳定性证据。",
              '6. GSV留出R@1：322为BoQ 375/384，A、AB、ABC三种子均376/384；280为BoQ/A/AB 377/384，ABC三种子376/384。因此目前并没有很强的留出收益，只能说训练损失明显下降。', '',
              '## 后续优先级（尚未启动新训练）', '',
              '先固定当前A+B、批次日程与优化设置，研究C的查询扰动是否失控，而非同时扩大网络、改损失和换采样。',
              '可预先设计三个对照：仅C1场景查询适配、仅C2查询特异注意力偏置、C1加入相对原查询范数的平滑径向上界并与C2联合。先用GSV留出评价检索及查询扰动，再按预先固定协议完成独立版本公开评测，不从本轮末步/EMA/种子中挑一个定稿。',
              '方向保持查询界可用：r=0.15*dq，ratio=||r||/(epsilon*||q_base||)，q=q_base+r/(1+ratio^4)^(1/4)。epsilon需在新实验前固定；这限制实际扰动而不是事后对描述子暴力加权。',
              '损失保护应单独对照其参考间隔定义、裁剪与权重是否足够，不可把多个结构和损失改动合并后声称已证明哪一项起作用。',
              '本轮保持失败结果与所有权重不变；不宣称已经超过分阶段版本，也不否定单阶段联合训练本身的可行性。', '',
              '完整R@1/5/10/20及每项翻盘检验见review.md；可重算证据见evaluation/*.npz、train.jsonl、gsv_diagnostics.json。']
    (OUT/'review_analysis.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (OUT/'analysis_evidence.json').write_text(json.dumps(dict(seed_summary=data, rank_flip=flips, last128=training), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__': main()
