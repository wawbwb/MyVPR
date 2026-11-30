"""Write fixed-final/EMA acceptance tables for the unified experiment."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest
from scripts.chapter3_joint_unified import OUT, CONFIG, ARMS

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
    targets={"pitts-val":7276.,"pitts-test":6394.,"msls-val":696.}
    for key,entry in acceptance.items():
        for label,summary in entry.items():
            if key.endswith("_322"):
                ds=key[:-4]
                summary["staged_mean_target"]=targets[ds]
                summary["reached_staged_target"]=summary["mean"]>=targets[ds]
    (OUT/"acceptance.json").write_text(json.dumps(acceptance,indent=2))
    lines=["# 单阶段 CRG-RBRA-DRA 固定末步复核报告","",
           "全部模型使用预先固定的最后一步。EMA 使用固定衰减率和偏差校正。",
           "训练与超参数筛选使用 GSV 训练子集及独立留出地点，地点清单和采样表随合同保存。",
           "B 的学习率按 GSV 留出区域 KL 选择，最终模型从精确零起点初始化。",
           "共同在线采样器由 abc42 驱动，所有训练臂使用完全相同的批次和网格增强。",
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
           "多网格增强作用于冻结特征图，与重新用更大图像执行骨干编码存在区别。",
           "每个种子的完整 R@1/R@5/R@10/R@20 计数可查各数据集原始 JSON 与逐查询 NPZ。"]
    (OUT/"review.md").write_text("\n".join(lines),encoding="utf8")

if __name__=="__main__":
    main()
