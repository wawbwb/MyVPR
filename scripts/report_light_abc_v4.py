"""Exact-amplitude evidence, 2x2 factor analysis and conditional formal results."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def factorial_effects(metrics):
    out={}
    for key in ('r1','mean_margin','boundary256_margin','worst10_margin'):
        y00,y01,y10,y11=[float(metrics[name][key]) for name in
            ('a_ref','ab_region_exact','ab_budget_only','ab_region_budget')]
        out[key]=dict(y00=y00,y01=y01,y10=y10,y11=y11,space_fixed_budget=y01-y00,
            budget_uniform_space=y10-y00,space_adaptive_budget=y11-y10,
            budget_with_space=y11-y01,interaction=y11-y10-y01+y00)
    return out


def report(root):
    root=Path(root);contract=read(root/'contract.json')
    status=read(root/'status.json') if (root/'status.json').exists() else dict(phase='pending')
    b=read(root/'b_selection.json') if (root/'b_selection.json').exists() else {}
    c=read(root/'c_acceptance.json') if (root/'c_acceptance.json').exists() else {}
    text=['# Lightweight ABC v4：精确最终等幅与预算×空间2×2对照','',
        f"状态：{status['phase']}；B门槛={b.get('passed','pending')}；C门槛={c.get('passed','pending')}；selected_b_mode={b.get('selected_b_mode')}。",'',
        'A/C结构、初始张量、训练日程与主损失保持v2/v3。没有regional_kl或gate_loss；只保留全模型梯度范数裁剪1.0。空间调制a=.14，无额外局部径向限幅，最终等幅通过同raw、同s_img反事实逐图验证。', '',
        'GSV共1536查询-图库事件，来自512张图像/128个留出地点；不是1536个独立样本。两网格各自固定BoQ最低256/154条为boundary256/worst10；galleryview0的384条子表兼容v2/v3。']
    datasets={};factors={}
    for phase in ('b','c'):
        path=root/'pilot'/f'{phase}_summary.json'
        if not path.exists():continue
        summary=read(path);datasets[phase]=summary
        text+=['',f'## {phase.upper()}阶段参数','', '| 模型 | A | B | C | 总计 |','|---|---:|---:|---:|---:|']
        for name,row in summary['last128'].items():
            p=row['parameters'];m=p['modules']
            text.append(f"| {name} | {m.get('MLGA',0)} | {m.get('SSBI',0)} | {m.get('ICQC',0)} | {p['total']} |")
        for grid,metrics in summary['grids'].items():
            text+=['',f'## {phase.upper()} GSV grid{grid}','',
                '| 模型 | R@1 /1536 | gview0 /384 | mean margin | boundary256 | fixed worst10 | 安全退化率vs A | vs budget | vs selected AB |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for name,row in metrics.items():
                rates=[]
                for key in ('safety_vs_a','safety_vs_budget','safety_vs_selected_ab'):
                    rates.append(f"{100*row[key]['rate']:.4f}%" if key in row else '—')
                text.append(f"| {name} | {row['r1']} | {row['gview0']['r1']} | {row['mean_margin']:.8f} | {row['boundary256_margin']:.8f} | {row['worst10_margin']:.8f} | "+' | '.join(rates)+' |')
            text+=['','| 模型 | 图级残差比均值 | 匹配前置能量比 | 最终同输入反事实比 | s_img均值 | m空间std | C/自身AB余弦距离 |',
                     '|---|---:|---:|---:|---:|---:|---:|']
            for name,row in metrics.items():
                diag=row.get('diagnostics')
                if not diag:continue
                keys=('image_ratio','energy_match_ratio','final_counterfactual_ratio','s_img','m_spatial_std','abc_vs_own_ab_cosine_distance')
                text.append('| '+name+' | '+' | '.join(f"{diag[k]['mean']:.8f}" if k in diag else '—' for k in keys)+' |')
            if phase=='b':
                factors[grid]=factorial_effects(metrics)
                text+=['',f'### grid{grid} 2×2因子效应（00=A，01=区域，10=预算，11=预算+区域）','',
                    '| 指标 | 空间:01−00 | 预算:10−00 | 空间边际:11−10 | 预算边际:11−01 | 交互:11−10−01+00 |',
                    '|---|---:|---:|---:|---:|---:|']
                for metric,effect in factors[grid].items():
                    keys=('space_fixed_budget','budget_uniform_space','space_adaptive_budget','budget_with_space','interaction')
                    text.append('| '+metric+' | '+' | '.join(f'{effect[k]:+.8f}' for k in keys)+' |')
        text+=['',f'## {phase.upper()}末128步损失与精确匹配','',
               '| 模型 | ab hinge均值 | ab hinge批激活率 | ab anchor | protect hinge | protect hinge批激活率 | protect anchor | 最终反事实误差均值(每批max) |',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,row in summary['last128'].items():
            keys=('ab_branch_hinge','ab_branch_hinge_active','ab_branch_anchor','protect_hinge','protect_hinge_active','protect_anchor','final_counterfactual_max_error')
            text.append('| '+name+' | '+' | '.join(f'{row[k]:.9f}' if k in row else '—' for k in keys)+' |')
    if factors:(root/'factorial_analysis.json').write_text(json.dumps(factors,indent=2)+'\n',encoding='utf-8')
    if b:
        text+=['','## B门槛：联合模式额外要求空间边际收益','','| 候选 | 通过 | 分数 | 未通过项 |','|---|---|---:|---|']
        for name,row in b['candidates'].items():
            failures=', '.join(k for k,v in row['checks'].items() if not v) or '无'
            text.append(f"| {name} | {row['passed']} | {row['score']:.9f} | {failures} |")
    if c:text+=['','## C门槛','',*[f'- {name}: {value}' for name,value in c['checks'].items()]]
    results={};directory=root/'formal/evaluation'
    if directory.exists():
        assert b.get('passed') and c.get('passed'),'Public data output before both gates'
        for size in (322,280):
            for ds in ('pitts-val','pitts-test','msls-val'):
                path=directory/f'{ds}_{size}.json'
                if not path.exists():continue
                data=read(path);results[path.stem]=data
                text+=['',f'## {ds} {size}×{size}: 固定1536步在线与EMA','',
                       '| 模型 | R@1 | R@5 | R@10 | R@20 | ΔBoQ正确查询数 |','|---|---:|---:|---:|---:|---:|']
                base=data['results']['boq']['counts'][0]
                for name,row in data['results'].items():
                    r=' | '.join(f'{v:.5f}' for v in row['recall'])
                    text.append(f"| {name} | {r} | {row['counts'][0]-base:+d} |")
                for suffix in ('','_ema'):
                    values=[data['results'][f'abc{s}{suffix}']['recall'][0] for s in (42,43,44)]
                    text+=['',f"ABC{suffix or ' online'}三种子R@1：{np.mean(values):.5f}±{np.std(values,ddof=1):.5f}%（样本标准差）。"]
                text+=['','| 成对翻盘 | 修复 | 损伤 | 净增 | 精确双侧p |','|---|---:|---:|---:|---:|']
                for name,row in data['paired'].items():
                    text.append(f"| {name} | {row['win']} | {row['loss']} | {row['net']:+d} | {row['p_two_sided']:.6g} |")
    (root/'review.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    analysis=['# v4：因子分解与完整性核查','',text[2],'',
        '同raw精确等幅是算子性质；不同训练臂的A权重和预算头可随训练各自变化，因此独立模型间最终残差幅度不必相等。需结合counterfactual精确比、实际图级残差均值及2×2因子差值解释。',
        '空间头和预算头的共同初始化分别一致。region_budget只有同时超过A及纯预算头的空间边际门槛才能参选，预算单独改善不能冒充空间改善。',
        'a=.14给出匹配系数≤1/.86，从而纯空间逐位置≤.018*1.14/.86=.02386047，联合预算≤1.22*.02386047=.02910977，无需额外局部径向界。相同整图安全界在等范数输入下有相同缩放，最终等幅按逐图<1e-6容差实测。',
        '1e-12公式在极近零输入下并非任意幅度的数学恒等式；工程断言针对实际非零残差，双零比值约定1，零起点delta仍精确为0。',
        'C安全退化率未限定单个网格，合同按双网格都≤1.5%解释；纯B的20门槛按用户指定用完整R@1不低于A、gview0不低于BoQ，未额外要求完整20不低于BoQ。','']
    if 'b' in datasets:
        for grid,metrics in datasets['b']['grids'].items():
            analysis+=[f'## grid{grid}空间与预算效应','']
            for name,reference in [('ab_pixel_exact','a_ref'),('ab_region_exact','a_ref'),('ab_budget_only','a_ref'),('ab_region_budget','ab_budget_only')]:
                r,ref=metrics[name],metrics[reference]
                analysis.append(f"- {name} 对 {reference}：R@1 {r['r1']-ref['r1']:+d}，boundary256 {r['boundary256_margin']-ref['boundary256_margin']:+.9f}，worst10 {r['worst10_margin']-ref['worst10_margin']:+.9f}；最终反事实比均值{r['diagnostics']['final_counterfactual_ratio']['mean']:.9f}，s_img均值{r['diagnostics']['s_img']['mean']:.7f}。")
            analysis.append('2×2完整主效应、条件边际与交互项见review.md和factorial_analysis.json；像素版作为额外空间结构对照，不混入区域2×2。')
    if len(results)==6:
        repo=root.resolve().parents[1]
        analysis+=['','## 322在线三种子均值：完整历史对比','',
                   '| 数据集 | BoQ | A42 | AB42 | v4 ABC均值 | v2 ABC均值 | 历史分阶段 | ΔBoQ | Δ历史分阶段 |',
                   '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for ds,staged in [('pitts-val',7276.33),('pitts-test',6395.33),('msls-val',695.67)]:
            data=results[ds+'_322'];r=data['results'];base=r['boq']['counts'][0]
            new=np.mean([r[f'abc{s}']['counts'][0] for s in (42,43,44)])
            old=read(repo/'logs/chapter3_light_abc_v2/formal/evaluation'/f'{ds}_322.json')['results']
            previous=np.mean([old[f'abc{s}']['counts'][0] for s in (42,43,44)])
            analysis.append(f"| {ds} | {base} | {r['a42']['counts'][0]} | {r['ab42']['counts'][0]} | {new:.3f} | {previous:.3f} | {staged:.2f} | {new-base:+.3f} | {new-staged:+.3f} |")
            pair=data['paired']['a42->ab42']
            analysis.append(f"\n{ds} A→AB：修复{pair['win']}、损伤{pair['loss']}、净增{pair['net']:+d}，p={pair['p_two_sided']:.6g}；v2 Pitts-test净减9条为描述性历史参照。")
        analysis+=['','全部在线与EMA同时报告，不按公开集挑种子、权重或C模式。成对p值未校正多重比较。']
    else:analysis+=['','公开集未评测或未全部完成，不读取历史公开结果作选型。若门槛失败，按规则停止，不补跑C或公开集。']
    analysis+=['','基准须与v2/v3在线及EMA误差为0；检查结果见baseline_reproduction.json。完整SHA256只读审计见history_*.json，源码快照见source/。',
               '1536事件复用512张图像，GSV边界均值改善与门槛通过均不等于独立样本显著性或公开泛化已被证明。','',
               '复现：`/home/wt/.conda/envs/VPR/bin/python -B scripts/run_light_abc_v4.py`；同合同中断恢复加`--resume`。']
    (root/'checked_analysis.md').write_text('\n'.join(analysis)+'\n',encoding='utf-8')
    outcome=dict(status=status,b_gate_passed=b.get('passed'),c_gate_passed=c.get('passed'),selected_b_mode=b.get('selected_b_mode'),
        public_allowed=bool(b.get('passed') and c.get('passed')),public_result_count=len(results),completed_public=len(results)==6,
        full_content_audits={s:(root/f'history_{s}.json').exists() for s in ('before','after_smoke','after_b_pilot','after_c_pilot','after_formal')},
        source_manifest=contract['sources'])
    (root/'acceptance.json').write_text(json.dumps(outcome,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='logs/chapter3_light_abc_v4');report(parser.parse_args().out)
