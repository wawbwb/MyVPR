"""Write fixed-final/EMA acceptance tables for the unified experiment."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest
from scripts.chapter3_joint_unified_v2 import OUT, CONFIG, ARMS

def engineering_acceptance():
    trace=json.loads((OUT/'train.json').read_text())['trace']
    final=json.loads((OUT/f"gsv_monitor_{CONFIG['steps']:04}.json").read_text())
    initial=json.loads((OUT/'b_initial.json').read_text())
    zero=json.loads((OUT/'zero_start.json').read_text())
    frozen=json.loads((OUT/'frozen_hash.json').read_text())
    result=dict(frozen_equal=frozen['before']==frozen['after'],
        zero_start=all(x['error']<1e-6 for rows in zero.values() for x in rows),
        steps=len(trace),public_selection=False,arms={})
    for name in ARMS:
        rows=[x[name] for x in trace];diagnostic=final[name]
        end=diagnostic['regions'];start=initial[name]['held_kl']
        wrong=sum((x['events'] or {}).get('wrong',0) for x in rows)
        bygrid={str(g):float(np.mean([x['residual_image_mean'] for x in rows[-256:] if x['grid']==g])) for g in (20,23)}
        result['arms'][name]=dict(actual_wrong_instances=wrong,wrong_ge3000=wrong>=3000 if name.startswith('abc') else None,
            held_kl=end['held_kl'],kl_drop_fraction=(start-end['held_kl'])/start,
            kl_drop_gt40=(start-end['held_kl'])/start>.4 if name!='a42' else None,
            weight_std=end['weight_std'],weight_std_ge15=end['weight_std']>=.15 if name!='a42' else None,
            tail_actual_residual_mean_by_grid=bygrid,grid23_in_working_range=.020<=bygrid['23']<=.024001,
            gradient_finite=all(np.isfinite(x['gradients']).all() for x in rows),retrieval=diagnostic['retrieval'])
    near=[final['a42']['retrieval']['boq']['near_margin'],final['a42']['retrieval']['abc']['near_margin'],
          final['ab42']['retrieval']['abc']['near_margin'],final['abc42']['retrieval']['abc']['near_margin']]
    result['gsv_fixed_near_cumulative']=near
    result['gsv_near_strictly_monotone']=all(a<b for a,b in zip(near,near[1:]))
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
    lines=["# 单阶段 CRG-RBRA-DRA 固定末步复核报告","",
           "全部模型使用预先固定的最后一步。EMA 使用固定衰减率和偏差校正。",
           "训练与超参数筛选使用 GSV 训练子集及独立留出地点，地点清单和采样表随合同保存。",
           "B 学习率预先固定为8e-4，最终模型从精确零起点初始化。",
           "所有训练臂共享模型无关的主批次，C焦点池由各自种子独立刷新。",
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
    analysis=["# v2 固定末步验收与实现存档", "", 
        "全部公开结果来自所有训练臂完成后的固定末步及固定EMA，未按公开集选步数、权重或超参。",
        "A的主卷积锚仅输入L12，L8/L10经并行条件补充进入残差。ConvMixer零输出初始化保留。",
        "B使用温度0.5、alpha0.4的区域倍率与恒等区间范数投影，20/23网格预算为0.009/0.024。",
        "C的图像门控调节共享查询偏置，专用48张焦点微批与主64张批次解耦，C梯度截断。",
        "挖掘保存当前ABC的Top4负例，并保存AB/ABC/BoQ首要干扰物的候选并集，每步选3个组成六元组。",
        "fix仅作用当前AB分差<=0的样本，正例保护与负例抬升约束单独计算。",
        "1536步，主批16地点x4视图，4096训练地点与128独立留出地点，三种子整网。",
        "B/C的作用须按逐查询结果和配对检验判定，工程检查通过不代表检索收益成立。", "",
        "## GSV工程验收", "", "```json", json.dumps(engineering,ensure_ascii=False,indent=2), "```", "",
        "## 322公开集验收", "", "| 数据集 | online均值 | EMA均值 | 分阶段目标 | online达到目标 | online严格累加 |", "|---|---:|---:|---:|---|---|"]
    for ds in ('pitts-val','pitts-test','msls-val'):
        item=acceptance[ds+'_322'];a=item['online'];e=item['_ema']
        analysis.append(f"| {ds} | {a['mean']:.2f} | {e['mean']:.2f} | {a['staged_mean_target']:.2f} | {a['reached_staged_target']} | {a['strictly_monotone']} |")
    analysis.extend(["", "完整R@1/5/10/20、种子方差与配对翻盘统计见review.md和acceptance.json。",
        "权重training.pt包含weights、optimizers、原始EMA累加器和trace，EMA浮点张量需除以1-0.995**1536。",
        "复现入口为scripts/chapter3_joint_unified_v2_run.py，source_manifest.json固定实际执行源码。"])
    (OUT/'review_analysis.md').write_text("\n".join(analysis),encoding='utf8')

if __name__=="__main__":
    main()
