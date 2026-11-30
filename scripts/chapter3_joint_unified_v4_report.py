"""GSV-only B selection and C gate, then fixed public reporting."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest
from scripts.chapter3_joint_unified_v4 import BASE_OUT,CONFIG,ARMS,B_MODES
OUT=BASE_OUT


def phase_summary(directory):
    trace=json.loads((directory/'train.json').read_text())['trace']
    zero=json.loads((directory/'zero_start.json').read_text())
    frozen=json.loads((directory/'frozen_hash.json').read_text())
    readonly=json.loads((directory/'readonly_audit.json').read_text())
    matched=json.loads((directory/'matched_ab.json').read_text())
    phase=json.loads((directory/'contract.json').read_text())['phase']
    final_path=directory/f'gsv_monitor_{len(trace):04}.json'
    final=json.loads(final_path.read_text()) if final_path.exists() else {}
    names=[name for name in trace[-1] if isinstance(trace[-1][name],dict)]
    out=dict(phase=phase,steps=len(trace),zero_start=all(r['error']<1e-6 for rows in zero.values() for r in rows),
        frozen_equal=frozen['before']==frozen['after'],readonly=readonly['passed'],matched_ab=matched['passed'],arms={})
    for name in names:
        rows=[entry[name] for entry in trace];tail=rows[-min(128,len(rows)):]
        ret=np.asarray([x['b_retrieval_gradient_norm'] for x in tail]);aux=np.asarray([x['b_aux_gradient_norm'] for x in tail])
        mode=rows[-1]['b_mode']
        item=dict(b_mode=mode,b_ret_mean=float(ret.mean()),b_aux_mean=float(aux.mean()),
            b_dominant_fraction=float((ret>aux).mean()),b_ret_dominates_aux=bool((ret>aux).all()),
            cap25_verified=all(x['b_aux_gradient_norm']<=.25*x['b_retrieval_gradient_norm']+1e-15
                for x in rows[1:]) if mode=='b_grad_cap25' else None,
            gradients_finite=all(np.isfinite(x['gradients']).all() for x in rows),
            true_wrong=sum((x['events'] or {}).get('wrong',0) for x in rows),
            fix_eligible=sum((x['events'] or {}).get('fix_eligible',0) for x in rows),
            keep_active_fraction=float(np.mean([x['events']['keep_active'] for x in tail if x['events'] is not None])) if rows[-1]['events'] is not None else None)
        if name in final:
            item['retrieval']={k:v for k,v in final[name]['retrieval'].items() if not isinstance(v,list)}
            item['regions']=final[name]['regions']
        out['arms'][name]=item
    return out


def gsv_report(phase,summary,conditions=None):
    lines=[f'# v4 GSV {phase}阶段','', '公共集未运行。全部方案锁定只使用GSV监控。',
        '', '| 模型 | GSV正确数/1536 | 近边界间隔 | 全池均值间隔 | B检索梯度均值 | B辅助梯度均值 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,v in summary['arms'].items():
        if 'retrieval' not in v:continue
        r=v['retrieval']['abc']
        lines.append(f"| {name} | {r['correct']} | {r['near_margin']:.6f} | {r['mean_margin']:.6f} | {v['b_ret_mean']:.3e} | {v['b_aux_mean']:.3e} |")
    if conditions is not None:lines+=['','```json',json.dumps(conditions,ensure_ascii=False,indent=2),'```']
    reference=OUT/'gsv_staged_reference.json'
    if reference.exists():lines+=['','分阶段权重只用于GSV参照，不用于模型初始化或门禁选择。','```json',json.dumps(json.loads(reference.read_text()),ensure_ascii=False,indent=2),'```']
    lines+=['','完整阶段诊断见各子目录gsv_acceptance.json；soft loss不提供逐查询硬保护保证。',
        'GSV先导与正式训练具有各自完整的512/1536步余弦周期。']
    for name in ('review.md','review_analysis.md'):(OUT/name).write_text('\n'.join(lines),encoding='utf8')


def finish_phase(phase,directory,manifest):
    from scripts import chapter3_joint_unified_v4 as core
    result=phase_summary(directory)
    (directory/'gsv_acceptance.json').write_text(json.dumps(result,indent=2))
    if phase=='b_screen':
        eligible=[name for name in B_MODES if result['arms'][name]['b_ret_dominates_aux']]
        conditions={k:result[k] for k in ('zero_start','frozen_equal','readonly')}
        assert all(conditions.values())
        rank=lambda name:(result['arms'][name]['retrieval']['abc']['correct'],
            result['arms'][name]['retrieval']['abc']['near_margin'],result['arms'][name]['retrieval']['abc']['mean_margin'],-B_MODES.index(name))
        selected=max(eligible,key=rank) if eligible else None
        selection=dict(selected_b_mode=selected,eligible=eligible,
            rule='all last128 steps ret_norm>aux_norm, then max(correct,near_margin,mean_margin); fixed mode-order tie break',
            candidates={name:result['arms'][name] for name in B_MODES},source_manifest=manifest,
            horizon=512,public_data_used=False)
        (OUT/'b_selection.json').write_text(json.dumps(selection,indent=2))
        (OUT/'acceptance.json').write_text(json.dumps(dict(phase=phase,public_evaluated=False,result=result),indent=2))
        gsv_report(phase,result)
        print('B selected',selected,eligible,flush=True)
    elif phase=='c_pilot':
        final=json.loads((directory/'gsv_monitor_0512.json').read_text())
        a=final['a42']['retrieval'];ab=final['ab42']['retrieval'];c=final['abc42']['retrieval']
        base=max(a['boq']['correct'],a['boq_native']['correct']);near=max(a['boq']['near_margin'],a['boq_native']['near_margin'])
        conditions=dict(zero_start=result['zero_start'],frozen_equal=result['frozen_equal'],readonly=result['readonly'],matched_ab=result['matched_ab'],
            b_ret_dominates_aux=result['arms']['abc42']['b_ret_dominates_aux'],
            hits_nondecreasing=base<=a['abc']['correct']<=ab['abc']['correct']<=c['abc']['correct'],
            abc_hits_above_boq=c['abc']['correct']>base,a_near_improved=a['abc']['near_margin']>near+.0015,
            abc_near_above_ab=c['abc']['near_margin']>c['ab']['near_margin'],
            c_error_gain=c['c_error_margin_gain']>.0010,c_near_safe_preserved=c['c_near_safe_mean_change']>=-.0005,
            safe_slack_violation_lt10=c['safe_slack_violation_fraction']<.10)
        selected=json.loads((OUT/'b_selection.json').read_text())['selected_b_mode']
        gate=dict(passed=all(conditions.values()),conditions=conditions,selected_b_mode=selected,
            source_manifest=manifest,b_selection_sha256=core.legacy.sha(OUT/'b_selection.json'),
            pilot_steps=512,horizon=512,public_authorized=all(conditions.values()),
            c_diagnostics=result['arms']['abc42']['retrieval'])
        (OUT/'pilot_acceptance.json').write_text(json.dumps(gate,indent=2))
        (OUT/'acceptance.json').write_text(json.dumps(dict(phase=phase,public_evaluated=False,pilot_gate=gate,result=result),indent=2))
        result['arms']['a42']=json.loads((OUT/'b_screen/gsv_acceptance.json').read_text())['arms']['a42']
        result['arms']['ab42']=json.loads((OUT/'b_selection.json').read_text())['candidates'][selected]
        gsv_report(phase,result,conditions)
        print('C pilot gate',gate['passed'],conditions,flush=True)


def main():
    evaluations=OUT/"evaluation"
    rows=[]
    metric_rows=[]
    acceptance={}
    for size in (322,280):
        for dataset in ("pitts-val","pitts-test","msls-val"):
            source=evaluations/f"{dataset}_{size}.json"
            if not source.exists():
                raise RuntimeError(f"Evaluation incomplete: {source}")
            report=json.loads(source.read_text())
            with np.load(evaluations/f"{dataset}_{size}_hits.npz") as archived:
                hits={name:archived[name] for name in archived.files}
            if size==322:
                expected={"pitts-val":7264,"pitts-test":6385,"msls-val":694}
                assert int(hits["boq"][:,0].sum())==expected[dataset], (dataset,"official baseline mismatch")
            summary={}
            for suffix in ("","_ema"):
                counts=[int(hits[name+suffix][:,0].sum()) for name in ("abc42","abc43","abc44")]
                seed_counts=np.asarray([hits[name+suffix].sum(0) for name in ("abc42","abc43","abc44")])
                recalls=seed_counts/len(hits["boq"])
                path=["boq","a42"+suffix,"ab42"+suffix,"abc42"+suffix]
                cumulative=[int(hits[name][:,0].sum()) for name in path]
                stats={}
                for a,b in zip(path,path[1:]):
                    ga=int((hits[b][:,0]&~hits[a][:,0]).sum())
                    lo=int((hits[a][:,0]&~hits[b][:,0]).sum())
                    stats[b+"_vs_"+a]=dict(gained=ga,lost=lo,net=ga-lo,
                        exact_p=float(binomtest(ga,ga+lo,.5).pvalue) if ga+lo else 1.)
                vs_boq={}
                for name in ARMS:
                    a,b="boq",name+suffix
                    ga=int((hits[b][:,0]&~hits[a][:,0]).sum())
                    lo=int((hits[a][:,0]&~hits[b][:,0]).sum())
                    vs_boq[b]=dict(gained=ga,lost=lo,net=ga-lo,
                        exact_p=float(binomtest(ga,ga+lo,.5).pvalue) if ga+lo else 1.)
                summary[suffix or "online"]=dict(seed_counts=counts,mean=float(np.mean(counts)),
                    sample_std=float(np.std(counts,ddof=1)),cumulative=cumulative,
                    strictly_monotone=all(a<b for a,b in zip(cumulative,cumulative[1:])),
                    paired=stats,vs_boq=vs_boq,seed_counts_all_k=seed_counts.tolist(),
                    mean_recall=recalls.mean(0).tolist(),sample_std_recall=recalls.std(0,ddof=1).tolist())
                rows.append(f"| {dataset} | {size} | {suffix or 'online'} | "
                            f"{' / '.join(map(str,cumulative))} | {np.mean(counts):.2f} ± {np.std(counts,ddof=1):.2f} |")
                cells=[f"{100*mu:.3f}±{100*sd:.3f}" for mu,sd in zip(recalls.mean(0),recalls.std(0,ddof=1))]
                metric_rows.append(f"| {dataset} | {size} | {suffix or 'online'} | "+" | ".join(cells)+" |")
            acceptance[f"{dataset}_{size}"]=summary
    targets={"pitts-val":7276+1/3,"pitts-test":6395+1/3,"msls-val":695+2/3}
    for key,entry in acceptance.items():
        for label,summary in entry.items():
            if key.endswith("_322"):
                ds=key[:-4]
                summary["staged_mean_target"]=targets[ds]
                summary["reached_staged_target"]=summary["mean"]>=targets[ds]
    engineering=phase_summary(OUT)
    acceptance['gsv_engineering']=engineering
    (OUT/'acceptance.json').write_text(json.dumps(acceptance,indent=2))
    lines=['# v4固定末步与固定EMA公开集结果','',
        '唯一配方由GSV B对照和C先导锁定，所有五臂训练1536步后才执行公共集。',
        '| 数据集 | 尺寸 | 权重 | BoQ / A / AB / ABC R@1命中 | ABC三种子均值±SD |',
        '|---|---:|---|---|---|',*rows,'',
        '| 数据集 | 尺寸 | 权重 | R@1 | R@5 | R@10 | R@20 |','|---|---:|---|---:|---:|---:|---:|',*metric_rows]
    (OUT/'review.md').write_text('\n'.join(lines),encoding='utf8')
    analysis=['# v4最终实现与历史对照','',
        '主锚CRG沿用v3，B四阶径向预算为23网格0.023和20网格0.009。',
        'B按GSV梯度主导及R@1/近边界/全局间隔字典序唯一锁定；C移除image_gate、学习率6e-4。',
        'C焦点批固定4排错+2近边界保护+2一般正确样本，使用单目标正例与分段比例slack。',
        '先导512步完整余弦周期与正式1536步完整周期分别计算；正式所有模块从零开始，不继承先导或分阶段权重。',
        'EMA固定0.995且偏差校正，全部原生缓存和v3预计算表只读复用。',
        '没有逐数据集选择在线/EMA、种子或中间步数。',
        '', '| 数据集322 | v4均值±SD | 对BoQ | v1均值 | v2均值 | 分阶段均值 | 对分阶段 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for ds in ('pitts-val','pitts-test','msls-val'):
        v=acceptance[ds+'_322']['online'];base_count=v['cumulative'][0]
        v1=json.loads(Path('logs/chapter3_joint_unified_v1/selected/acceptance.json').read_text())[ds+'_322']['online']['mean']
        v2=json.loads(Path('logs/chapter3_joint_unified_v2/acceptance.json').read_text())[ds+'_322']['online']['mean']
        target=v['staged_mean_target']
        analysis.append(f"| {ds} | {v['mean']:.2f}±{v['sample_std']:.2f} | {v['mean']-base_count:+.2f} | {v1:.2f} | {v2:.2f} | {target:.2f} | {v['mean']-target:+.2f} |")
    analysis+=['','## GSV方案锁定','',json.dumps(json.loads((OUT/'b_selection.json').read_text()),ensure_ascii=False,indent=2),
        '', '## GSV先导验收','',json.dumps(json.loads((OUT/'pilot_acceptance.json').read_text())['conditions'],ensure_ascii=False,indent=2),
        '', '## 分阶段GSV参照','',json.dumps(json.loads((OUT/'gsv_staged_reference.json').read_text()),ensure_ascii=False,indent=2),
        '', '原始逐查询NPZ、精确配对翻盘及未达标项见acceptance.json与evaluation目录。']
    (OUT/'review_analysis.md').write_text('\n'.join(analysis),encoding='utf8')


if __name__=='__main__':main()
