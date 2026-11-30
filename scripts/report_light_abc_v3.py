"""B-only mechanism evidence and conditional public results; never select here."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def report(root):
    root = Path(root)
    status = read(root/'status.json') if (root/'status.json').exists() else dict(phase='pending')
    contract = read(root/'contract.json')
    b = read(root/'b_selection.json') if (root/'b_selection.json').exists() else {}
    c = read(root/'c_acceptance.json') if (root/'c_acceptance.json').exists() else {}
    text = ['# Lightweight ABC v3：B机制与幅度匹配对照', '',
            f"状态：{status['phase']}；B门槛={b.get('passed','pending')}；C门槛={c.get('passed','pending')}；selected_b_mode={b.get('selected_b_mode')}。", '',
            'A/C架构、共同初始张量、批次日程与主检索损失固定为v2；仅比较B的五种机制，移除B门控均值正则。区域引导仅作用B，辅助梯度范数不超过B检索梯度的25%。', '',
            'GSV为128个留出地点、四种图库视图各384次查询，总1536个查询-图库事件（不是1536张独立查询图像）。每个网格在冻结BoQ上固定最低256条间隔及最低154条worst10子集；候选自身最差154条另作诊断，不混入门槛。']
    summaries = {}
    for kind in ('b', 'c'):
        path = root/'pilot'/f'{kind}_summary.json'
        if not path.exists(): continue
        summary = read(path); summaries[kind] = summary
        text += ['', f'## GSV {kind.upper()} 阶段参数', '', '| 训练臂 | A | B | C | 总计 |', '|---|---:|---:|---:|---:|']
        for name, tail in summary['last128'].items():
            p = tail['parameters']; m = p['modules']
            text.append(f"| {name} | {m.get('MLGA',0)} | {m.get('SSBI',0)} | {m.get('ICQC',0)} | {p['total']} |")
        for grid, metrics in summary['grids'].items():
            text += ['', f'## GSV {kind.upper()} grid{grid}', '',
                     '| 模型 | R@1 /1536 | gview0 R@1 /384 | 全体间隔 | boundary256 | worst10 | 对A安全退化率 | 对选定AB安全退化率 |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|']
            for name, row in metrics.items():
                ab_rate = row.get('safety_vs_selected_ab', {}).get('rate')
                ab_text = f'{100*ab_rate:.3f}%' if ab_rate is not None else '—'
                text.append(f"| {name} | {row['r1']} | {row['gview0']['r1']} | {row['mean_margin']:.7f} | {row['boundary256_margin']:.7f} | {row['worst10_margin']:.7f} | {100*row['safety_vs_a']['rate']:.3f}% | {ab_text} |")
            text += ['', '| 模型 | 图级残差比均值 | 匹配阶段能量比 | 局部界后能量比 | 最终能量比 | m RMS | m空间std | C/自身AB余弦距离 |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|']
            for name, row in metrics.items():
                diag = row.get('diagnostics')
                if not diag: continue
                keys = ['image_ratio', 'energy_match_ratio', 'post_local_energy_ratio', 'final_energy_ratio', 'm_rms', 'm_spatial_std', 'abc_vs_own_ab_cosine_distance']
                text.append('| '+name+' | '+' | '.join(f"{diag[k]['mean']:.7f}" if k in diag else '—' for k in keys)+' |')
        text += ['', f'## {kind.upper()}阶段末128步：真实hinge与anchor分开记录', '',
                 '| 模型 | AB hinge均值 | AB hinge批激活率 | AB anchor | C hinge均值 | C hinge批激活率 | protect hinge均值 | protect hinge批激活率 | protect anchor | KL/ret最大预算内的平均比率 |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, row in summary['last128'].items():
            keys = ['ab_branch_hinge', 'ab_branch_hinge_active', 'ab_branch_anchor', 'abc_branch_hinge', 'abc_branch_hinge_active', 'protect_hinge', 'protect_hinge_active', 'protect_anchor', 'b_kl_to_ret_ratio']
            text.append('| '+name+' | '+' | '.join(f'{row[k]:.8f}' if k in row else '—' for k in keys)+' |')
    if b:
        text += ['', '## B门槛：幅度对照不参选', '', '| 候选 | 合格 | 分数 | 未通过项 |', '|---|---|---:|---|']
        for name, row in b['candidates'].items():
            failed = ', '.join(k for k, v in row['checks'].items() if not v) or '无'
            text.append(f"| {name} | {row['passed']} | {row['score']:.8f} | {failed} |")
    if c:
        text += ['', '## C门槛', '', *[f'- {name}: {value}' for name, value in c['checks'].items()]]
    results = {}
    eval_dir = root/'formal/evaluation'
    if eval_dir.exists():
        assert b.get('passed') and c.get('passed'), 'Public directory exists before both gates'
        for size in (322, 280):
            for ds in ('pitts-val', 'pitts-test', 'msls-val'):
                path = eval_dir/f'{ds}_{size}.json'
                if not path.exists(): continue
                item = read(path); results[path.stem] = item
                text += ['', f'## {ds} {size}×{size}，固定末步与EMA', '', '| 模型 | R@1 | R@5 | R@10 | R@20 | ΔBoQ R@1条数 |', '|---|---:|---:|---:|---:|---:|']
                base = item['results']['boq']['counts'][0]
                for name, row in item['results'].items():
                    recalls = ' | '.join(f'{v:.4f}' for v in row['recall'])
                    text.append(f"| {name} | {recalls} | {row['counts'][0]-base:+d} |")
                for suffix in ('', '_ema'):
                    values = [item['results'][f'abc{s}{suffix}']['recall'][0] for s in (42, 43, 44)]
                    text += ['', f"ABC{suffix or ' online'}三种子R@1均值±样本标准差：{np.mean(values):.5f}±{np.std(values,ddof=1):.5f}%。"]
                text += ['', '| 成对翻盘 | 修复 | 损伤 | 净增 | 双侧p |', '|---|---:|---:|---:|---:|']
                for name, row in item['paired'].items():
                    text.append(f"| {name} | {row['win']} | {row['loss']} | {row['net']:+d} | {row['p_two_sided']:.6g} |")
    (root/'review.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    analysis = ['# v3机制解释与验收', '', text[2], '',
        '## 因果边界', '',
        'none与均匀1.328是幅度诊断；像素与区域是评分结构对照；region_l2match与region_guided的结构和初始张量完全相同，差异仅在检索梯度预算内的KL引导。所有主检索公式固定。',
        '严格L2能量匹配发生在额外局部安全界之前。0.024平滑界即使未越界也缩小向量，且A不经过这道额外界，因此匹配阶段1.0不保证最终残差同幅度。需同时查看局部界后与最终能量比，不能将所有差异直接归因为空间可靠性。',
        'uniform_amp_ctrl的调制场方差为零，残差继承A的空间结构，残差空间方差不必为零。原始分数空间去均值也不保证tanh后的调制均值精确为1。',
        'scores末层公共偏置被空间中心化与softmax平移不变性抵消，其梯度可为零。工程检查要求每个启用层有非零有限梯度，不人为制造每个标量都非零的梯度。',
        '四图库事件复用512张留出图像，且同地点视图相关；1536并不代表1536个独立样本。GSV门槛是开发标准，不是泛化证明。', '']
    if 'b' in summaries:
        for grid, metrics in summaries['b']['grids'].items():
            a = metrics['a_ref']
            analysis += [f'## B对照 grid{grid}', '']
            for name in ('ab_amp_ctrl', 'ab_pixel_l2match', 'ab_region_l2match', 'ab_region_guided'):
                row = metrics[name]; diag = row['diagnostics']
                analysis.append(f"- {name} 对A：R@1 {row['r1']-a['r1']:+d}，boundary256 {row['boundary256_margin']-a['boundary256_margin']:+.8f}，worst10 {row['worst10_margin']-a['worst10_margin']:+.8f}，安全退化率{100*row['safety_vs_a']['rate']:.3f}%；最终图级残差比均值{diag['image_ratio']['mean']:.7f}。")
    if len(results) == 6:
        repo = root.resolve().parents[1]
        old_paths = {'v1': repo/'logs/chapter3_light_abc_v1/evaluation', 'v2': repo/'logs/chapter3_light_abc_v2/formal/evaluation'}
        analysis += ['', '## 322在线三种子均值：相对官方及历史结果', '',
                     '| 数据集 | BoQ | v1 ABC均值 | v2 ABC均值 | v3 ABC均值 | 历史分阶段 | ΔBoQ | Δ分阶段 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for ds, staged in [('pitts-val', 7276.33), ('pitts-test', 6395.33), ('msls-val', 695.67)]:
            item = results[ds+'_322']['results']; base = item['boq']['counts'][0]
            value = np.mean([item[f'abc{s}']['counts'][0] for s in (42, 43, 44)])
            previous = []
            for folder in old_paths.values():
                old = read(folder/f'{ds}_322.json')['results']
                previous.append(float(np.mean([old[f'abc{s}']['counts'][0] for s in (42, 43, 44)])))
            analysis.append(f'| {ds} | {base} | {previous[0]:.3f} | {previous[1]:.3f} | {value:.3f} | {staged:.2f} | {value-base:+.3f} | {value-staged:+.3f} |')
            pair = results[ds+'_322']['paired']['a42->ab42']
            analysis.append(f"\n{ds} A→AB：修复{pair['win']}、损伤{pair['loss']}、净增{pair['net']:+d}，p={pair['p_two_sided']:.6g}（未做多重比较校正）。")
        analysis += ['', 'v2的322 Pitts-test A→AB净减9条为历史描述性参照；是否解决必须依据上面的固定正式对照，不能依据个别种子或EMA最好结果。']
    else:
        analysis += ['', '公开集尚未评测或尚未全部完成，不读取历史v1/v2公开指标作选型比较。若B或C门槛失败，此处保留停止结论，不补跑公开集或宣称追平历史分阶段。']
    analysis += ['', '完整分支hinge/anchor、逐图残差均值、匹配与最终能量比、KL动态系数和实际梯度比保存在train.jsonl及末128步汇总。', '',
                 '复现：`/home/wt/.conda/envs/VPR/bin/python -B scripts/run_light_abc_v3.py`；同一合同中断恢复加`--resume`。']
    (root/'checked_analysis.md').write_text('\n'.join(analysis)+'\n', encoding='utf-8')
    outcome = dict(status=status, b_gate_passed=b.get('passed'), c_gate_passed=c.get('passed'),
        selected_b_mode=b.get('selected_b_mode'), completed_public=len(results) == 6,
        public_result_count=len(results), public_allowed=bool(b.get('passed') and c.get('passed')),
        full_content_audits={label: (root/f'history_{label}.json').exists() for label in ('before', 'after_smoke', 'after_b_pilot', 'after_c_pilot', 'after_formal')},
        source_manifest=contract['sources'])
    (root/'acceptance.json').write_text(json.dumps(outcome, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--out', default='logs/chapter3_light_abc_v3')
    report(parser.parse_args().out)
