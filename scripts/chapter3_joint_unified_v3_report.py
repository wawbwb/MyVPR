"""Write fixed-final/EMA acceptance tables for the unified experiment."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest
from scripts.chapter3_joint_unified_v3 import BASE_OUT, CONFIG, ARMS
OUT=BASE_OUT

def engineering_acceptance():
    return json.loads((OUT/'gsv_acceptance.json').read_text())


def write_gsv_acceptance(directory,steps,pilot=False):
    import hashlib
    from scripts import chapter3_joint_unified_v3 as core
    trace=json.loads((directory/'train.json').read_text())['trace']
    final=json.loads((directory/f'gsv_monitor_{steps:04}.json').read_text())
    zero=json.loads((directory/'zero_start.json').read_text())
    frozen=json.loads((directory/'frozen_hash.json').read_text())
    read_only=json.loads((directory/'readonly_audit.json').read_text())
    result=dict(steps=steps,frozen_equal=frozen['before']==frozen['after'],
        zero_start=all(x['error']<1e-6 for rows in zero.values() for x in rows),
        readonly_passed=read_only['passed'],matched_ab42_abc42_final=trace[-1]['matched_ab42_abc42'],
        public_evaluation_started=False,arms={})
    for name in final:
        rows=[x[name] for x in trace];tail=rows[-min(128,len(rows)):]
        events=[x['events'] for x in tail if x['events'] is not None]
        pools=[json.loads(p.read_text()) for p in directory.glob(f'focal_{name}_*.json')]
        error_queries={e['q'] for p in pools for e in p['events'] if e['pool']=='error'}
        result['arms'][name]=dict(retrieval=final[name]['retrieval'],regions=final[name]['regions'],
            true_wrong_instances=sum((x['events'] or {}).get('wrong',0) for x in rows),
            fix_eligible_instances=sum((x['events'] or {}).get('fix_eligible',0) for x in rows),
            error_pool_unique_queries=len(error_queries),
            keep_active_fraction=float(np.mean([e['keep_active'] for e in events])) if events else None,
            tail_global_residual_mean=float(np.mean([x['residual_image_mean'] for x in tail])),
            gradients_finite=all(np.isfinite(x['gradients']).all() for x in rows))
    a,ab,c=(final[x]['retrieval'] for x in ('a42','ab42','abc42'))
    base_count=max(a['boq']['correct'],a['boq_native']['correct'])
    base_near=max(a['boq']['near_margin'],a['boq_native']['near_margin'])
    conditions=dict(zero_start=result['zero_start'],frozen_equal=result['frozen_equal'],
        readonly=result['readonly_passed'],matched_ab=result['matched_ab42_abc42_final'],
        a_hits_above_boq=a['abc']['correct']>base_count,
        ab_hits_above_boq=ab['abc']['correct']>base_count,
        a_near_above_boq=a['abc']['near_margin']>base_near,
        ab_near_above_boq=ab['abc']['near_margin']>base_near,
        c_hits_above_ab=c['abc']['correct']>c['ab']['correct'],
        c_safe_mean_preserved=c['safe_margin_change']>=-1e-6,
        c_keep_active_gt25=result['arms']['abc42']['keep_active_fraction']>.25)
    result['conditions']=conditions;result['passed']=all(conditions.values())
    (directory/'gsv_acceptance.json').write_text(json.dumps(result,indent=2))
    if pilot:
        gate=dict(passed=result['passed'],conditions=conditions,pilot_steps=steps,
            core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
            source_manifest=json.loads((directory/'source_manifest.json').read_text()),
            pilot_acceptance_sha256=hashlib.sha256((directory/'gsv_acceptance.json').read_bytes()).hexdigest(),
            public_authorized=result['passed'])
        (BASE_OUT/'pilot_acceptance.json').write_text(json.dumps(gate,indent=2))
        rows=[]
        for key,label in [('a42','A'),('ab42','A+B'),('abc42','A+B+C')]:
            v=final[key]['retrieval'];metric=v['abc']
            rows.append(f"| {label} | {metric['correct']} | {metric['near_margin']:.6f} | {v['safe_margin_change']:.6f} |")
        report=['# v3 GSV全池先导实验验收','',
            '固定512步先导实验；不继承为正式权重。全部模型仅使用GSV训练缓存。',
            '128留出地点查询检索4224地点单视角图库，共1536次查询。近边界集合按冻结BoQ固定，包含128个最接近零间隔的查询。',
            '主BoQ参考与AB/ABC使用相同FP16缓存恢复为FP32读出，同时核验原始native-FP32缓存BoQ参考。',
            f"先导验收通过：{result['passed']}。未通过时不运行正式五臂与公共集评测。",'',
            '| 模型 | R@1正确数/1536 | 固定近边界平均间隔 | C相对AB安全平均间隔变化 |',
            '|---|---:|---:|---:|',f"| BoQ（缓存精度匹配） | {a['boq']['correct']} | {a['boq']['near_margin']:.6f} | — |",
            f"| BoQ（原始精度缓存） | {a['boq_native']['correct']} | {a['boq_native']['near_margin']:.6f} | — |",*rows,'',
            '```json',json.dumps(conditions,ensure_ascii=False,indent=2),'```','',
            '以下为全部GSV诊断，soft keep是惩罚目标，不构成逐查询不退化的硬保证；keep激活率低本身也不能证明代码错误。',
            '```json',json.dumps(result,ensure_ascii=False,indent=2),'```']
        for name in ('review_analysis.md','review.md'):(BASE_OUT/name).write_text('\n'.join(report),encoding='utf8')
        (BASE_OUT/'acceptance.json').write_text(json.dumps(dict(phase='GSV-pilot',public_evaluated=False,result=result),indent=2))
        print('GSV pilot gate',gate['passed'],conditions,flush=True)
    return result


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
    engineering=engineering_acceptance()
    acceptance['gsv_engineering']=engineering
    (OUT/"acceptance.json").write_text(json.dumps(acceptance,indent=2))
    lines=["# v3 单阶段 CRG-RBRA-DRA 固定末步复核报告","",
           "全部模型使用预先固定的最后一步。EMA 使用固定衰减率和偏差校正。",
           "训练与超参数筛选使用 GSV 训练子集及独立留出地点，地点清单和采样表随合同保存。",
           "B学习率固定5e-4、辅助KL权重0.02；全部模型从零起点开始。",
           "主批次共享冻结BoQ六对难地点+四个随机地点日程；C使用4096地点独立在线图库。",
           "A/B 由中间检索目标共同优化，C 的梯度在 A+B 特征接口截断。",
           "严格单调累加是经验验收目标，按观测值逐项判断。",
           "",
           "| Dataset | Size | Weights | BoQ / A / AB / ABC R@1 counts | ABC three-seed mean ± SD |",
           "|---|---:|---|---|---|",*rows,"",
           "下表为三个完整模型种子的召回率均值±样本标准差，单位为百分比。","",
           "| 数据集 | 尺寸 | 权重 | R@1 | R@5 | R@10 | R@20 |",
           "|---|---:|---|---:|---:|---:|---:|",*metric_rows,"",
           "acceptance.json 保存全部成对纠错/退化、精确检验和目标是否达到的判断。",
           "公共集只评测固定末步与同步 EMA，不参与步数、种子或超参数选择。",
           "不同模块配置在共有结构上采用匹配初始化，每个训练臂拥有独立且连续的优化器状态。",
           "20/23网格分别由280/322原生图像前向得到，未对缓存特征插值或平移。",
           "每个种子的完整 R@1/R@5/R@10/R@20 计数可查各数据集原始 JSON 与逐查询 NPZ。"]
    (OUT/"review.md").write_text("\n".join(lines),encoding="utf8")
    analysis=["# v3 固定末步验收与实现存档", "", 
        "全部公开结果来自所有训练臂完成后的固定末步及固定EMA，未按公开集选步数、权重或超参。",
        "A的主卷积锚仅输入L12，L8/L10经并行条件补充进入残差。ConvMixer零输出初始化保留。",
        "B使用温度0.5、alpha0.35的区域权重、能量归一化和方向保持四阶软限幅；20/23预算0.009/0.022。",
        "C的图像门控调节共享查询偏置，专用48张焦点微批与主64张批次解耦，C梯度截断。",
        "六元组保留BoQ、AB、ABC三种空间的首要干扰物，核验单目标元组间隔与全库挖掘间隔一致。",
        "C主间隔只用目标正例，fix作用AB<=0.002，保护目标为max(BoQ,AB)-0.0015，不设0.025截断。",
        "1536步，主批16地点x4视图，4096训练地点与128独立留出地点，三种子整网。",
        "B/C的作用须按逐查询结果和配对检验判定，工程检查通过不代表检索收益成立。", "",
        "## GSV工程验收", "", "```json", json.dumps(engineering,ensure_ascii=False,indent=2), "```", "",
        "## 322公开集验收", "", "| 数据集 | online均值 | EMA均值 | 分阶段目标 | online达到目标 | online严格累加 |", "|---|---:|---:|---:|---|---|"]
    for ds in ('pitts-val','pitts-test','msls-val'):
        item=acceptance[ds+'_322'];a=item['online'];e=item['_ema']
        analysis.append(f"| {ds} | {a['mean']:.2f} | {e['mean']:.2f} | {a['staged_mean_target']:.2f} | {a['reached_staged_target']} | {a['strictly_monotone']} |")
    analysis.extend(["", "完整R@1/5/10/20、种子方差与配对翻盘统计见review.md和acceptance.json。",
        "权重training.pt包含weights、optimizers、原始EMA累加器和trace，EMA浮点张量需除以1-0.995**1536。",
        "复现入口为scripts/chapter3_joint_unified_v3_run.py，source_manifest.json固定实际执行源码。"])
    (OUT/'review_analysis.md').write_text("\n".join(analysis),encoding='utf8')

if __name__=="__main__":
    main()
