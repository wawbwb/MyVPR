"""Preregistered pilot decision and conditional formal results, no selection."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def report(root):
    root = Path(root); selection = read(root/'selection.json')
    pilot = read(root/'pilot_summary.json'); specification = read(root/'contract.json')
    status = read(root/'status.json') if (root/'status.json').exists() else {}
    text = ['# Lightweight ABC v2：预注册GSV对照与正式评测', '',
            f"流水线状态：{status.get('phase','pilot')}。GSV放行：{selection['passed']}；选定C：{selection['selected_c_mode']}。", '',
            '仅以GSV固定末步在线权重作门槛和选型；不按EMA或公开集选型。所有5臂均从零训练1536步，共用固定批次日程；无历史权重继承。', '',
            '## GSV试验参数量', '', '| 对照臂 | A | B | C | 总参数 |', '|---|---:|---:|---:|---:|']
    for name, record in pilot['last128'].items():
        p = record['parameters']; m = p['modules']
        text.append(f"| {name} | {m.get('MLGA',0)} | {m.get('SSBI',0)} | {m.get('ICQC',0)} | {p['total']} |")
    for grid in ('23', '20'):
        text += ['', f'## GSV grid={grid}，384条留出查询，4224地点图库', '',
                 '| 模型 | R@1条数 | 全体平均间隔 | 最小64条BoQ间隔子集 | 最差10%平均间隔 | 安全查询退化率 | 残差空间std | C/AB余弦距离 | 查询偏移上限实测 |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, m in pilot['grids'][grid].items():
            text.append(f"| {name} | {m['r1']} | {m['mean_margin']:.6f} | {m['boundary64_margin']:.6f} | {m['worst10_margin']:.6f} | {100*m['safety_degradation_rate']:.3f}% | {m.get('patch_ratio_spatial_std',{}).get('mean',0):.7f} | {m.get('abc_vs_own_ab_cosine_distance',{}).get('mean',0):.7f} | {m.get('query_relative_shift',{}).get('maximum',0):.7f} |")
    text += ['', '## 预设放行条件逐项核验', '', '| 候选 | 全部通过 | 分数 | 未通过项 |', '|---|---|---:|---|']
    for name, c in selection['candidates'].items():
        failed = ', '.join(k for k, v in c['checks'].items() if not v) or '无'
        text.append(f"| {name} | {c['passed']} | {c['score']:.7f} | {failed} |")
    text += ['', '筛选条件：23网格C/AB余弦距离≤0.030；双网格R@1均不低于BoQ且23不低于独立AB；23网格近边界间隔严格优于独立AB及BoQ；安全查询退化率≤5%。分数为23近边界间隔+0.5×20近边界间隔。', '',
             '## 后128步：同网AB底盘及保护项', '',
             '| 模型 | AB分支损失 | 相对独立AB损失变化 | protect非零批次比例 | protect均值 |', '|---|---:|---:|---:|---:|']
    for name, row in pilot['last128'].items():
        text.append(f"| {name} | {row['ab_loss']:.7f} | {row['ab_loss_minus_independent_ab']:+.7f} | {100*row['protect_activation']:.2f}% | {row['protect_mean']:.7f} |")
    formal = root/'formal'/'evaluation'; results = {}
    if formal.exists():
        assert selection['passed'], 'Public evaluation exists despite failed gate'
        for size in (322, 280):
            for ds in ('pitts-val', 'pitts-test', 'msls-val'):
                path = formal/f'{ds}_{size}.json'
                if not path.exists(): continue
                payload = read(path); results[path.stem] = payload
                text += ['', f'## {ds}, {size}×{size}（固定末步与EMA，不择优）', '',
                         '| 模型 | R@1 | R@5 | R@10 | R@20 | ΔBoQ R@1 pp |', '|---|---:|---:|---:|---:|---:|']
                base = payload['results']['boq']['recall'][0]
                for name, row in payload['results'].items():
                    r = row['recall']
                    text.append(f'| {name} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[0]-base:+.4f} |')
                for suffix in ('', '_ema'):
                    r1 = [payload['results'][f'abc{s}{suffix}']['recall'][0] for s in (42, 43, 44)]
                    text += ['', f"完整ABC{suffix or ' online'}三种子均值±样本标准差：{np.mean(r1):.4f}±{np.std(r1,ddof=1):.4f}%。"]
                text += ['', '| R@1成对翻盘 | 修复 | 损伤 | 净变化 | 精确双侧p |', '|---|---:|---:|---:|---:|']
                for name, row in payload['paired'].items():
                    text.append(f"| {name} | {row['win']} | {row['loss']} | {row['net']:+d} | {row['p_two_sided']:.6g} |")
    audits = {name: (root/f'history_{name}.json').exists() for name in ('before', 'after_smoke', 'after_pilot', 'after_formal')}
    outcome = dict(pilot_passed=selection['passed'], selected_c_mode=selection['selected_c_mode'],
        public_evaluation_count=len(results), public_allowed=selection['passed'], completed_public=len(results) == 6,
        pipeline_status=status, full_content_audits=audits, source_manifest=specification['sources'],
        stopped_as_required=not selection['passed'] and not results)
    (root/'acceptance.json').write_text(json.dumps(outcome, indent=2)+'\n', encoding='utf-8')
    (root/'review.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    analysis = ['# Lightweight ABC v2：GSV证据及因果解释边界', '', text[2], '',
        '## C子路径', '',
        '以下是修复后、同初始化、同损失与同日程的C路径对照。因为C1加了范数上界、C2新增场景条件、损失及反传也变了，不能仅凭这些结果严格证明v1未受约束版本的退化完全来自哪一条路径。v1的66%–71%查询改写是结构风险证据，而非已完成的旧结构单因素因果实验。', '']
    for name in ('abc_c1', 'abc_c2', 'abc_c12'):
        m = pilot['grids']['23'][name]; ab = pilot['grids']['23']['ab_v2']
        analysis.append(f"- {name}：R@1相对独立AB {m['r1']-ab['r1']:+d}；近边界间隔变化{m['boundary64_margin']-ab['boundary64_margin']:+.7f}；余弦距离{m['abc_vs_own_ab_cosine_distance']['mean']:.7f}；安全退化率{100*m['safety_degradation_rate']:.3f}%。门槛通过={selection['candidates'][name]['passed']}。")
    analysis += ['', '## B的空间差异与检索增量', '']
    for grid in ('23', '20'):
        a = pilot['grids'][grid]['a_v2']; ab = pilot['grids'][grid]['ab_v2']
        analysis.append(f"- grid{grid}：A残差空间std={a['patch_ratio_spatial_std']['mean']:.7f}，AB={ab['patch_ratio_spatial_std']['mean']:.7f}；AB相对A的R@1变化={ab['r1']-a['r1']:+d}。AB使用同一raw/gate/cap改为先门控的纯算子反事实std={ab['counterfactual_gate_before_bound_patch_std']['mean']:.7f}，正常实现先限幅后门控std={ab['patch_ratio_spatial_std']['mean']:.7f}，平均整图缩放系数={ab['image_scale']['mean']:.6f}。")
    analysis += ['', '空间标准差增加不自动等于稳定地标识别或检索改善。v1与v2还同时更改上界、门控范围/初始化、损失与C反传，不能把跨版本变化全部归因于算子顺序；同raw/gate/cap反事实只验证算子层面的差异，不代替独立训练的检索对照。', '',
        '## 正式跨域与历史分阶段均值比较', '']
    if not results:
        analysis += ['尚未读取公开集。本轮若GSV无候选通过，按预设规则停止，不能报告不存在的公开集或历史分阶段差值。历史参考值7276.33 / 6395.33 / 695.67仅作为以后322尺度同查询协议下的描述性对照，不参与选型。']
    else:
        historical = {'pitts-val': 7276.33, 'pitts-test': 6395.33, 'msls-val': 695.67}
        analysis += ['下表仅对322尺度固定末步在线三种子均值作描述性比较；历史均值来自用户提供值，未据此选型。', '',
            '| 数据集 | BoQ | 独立A42 | 独立AB42 | ABC三种子均值 | ΔBoQ | ΔAB42 | 历史分阶段均值 | Δ历史 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for ds, old in historical.items():
            item = results.get(ds+'_322')
            if item is None: continue
            r = item['results']; abc = np.mean([r[f'abc{s}']['counts'][0] for s in (42, 43, 44)])
            b, a, ab = [r[k]['counts'][0] for k in ('boq', 'a42', 'ab42')]
            analysis.append(f'| {ds} | {b} | {a} | {ab} | {abc:.3f} | {abc-b:+.3f} | {abc-ab:+.3f} | {old:.2f} | {abc-old:+.3f} |')
        analysis += ['', 'EMA及其他尺度亦完整列于review.md，不从公开结果回选某个种子或权重。GSV通过只表示达到开发门槛，并不保证公开集一定有效或严格单调。']
    analysis += ['', '两种网格的边界64条查询均在该网格冻结BoQ间隔上预先固定；最差10%取39条候选最低间隔。成对p值未作多重比较校正。', '',
        '复现：`/home/wt/.conda/envs/VPR/bin/python -B scripts/run_light_abc_v2.py`；意外中断恢复加`--resume`。']
    (root/'review_analysis.md').write_text('\n'.join(analysis)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--out', default='logs/chapter3_light_abc_v2')
    report(parser.parse_args().out)
