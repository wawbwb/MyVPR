"""Progress and complete report from fixed-final-step counts and saved queries."""
import json
from pathlib import Path
import numpy as np
from scripts.train_light_abc_vpr import paired

ARMS=("baseline","arm_a","arm_b","arm_ab","arm_ab_loss")
DATA=("pitts-val","pitts-test","msls-val")


def read(path):return json.loads(path.read_text())


def build_report(root):
    lines=["# Chapter3 final ablation 4k","","seed42固定；四臂同一4000步实时图像序列，warmup200后余弦到0，仅评测4000步权重。","",
        "| Model | Params(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | ΔBoQ总命中 |",
        "|---|---:|---|---|---|---:|"]
    results={};hits={}
    for arm in ARMS:
        results[arm]={};hits[arm]={};cells=[];total=0;complete=True
        param=0 if arm=="baseline" else read(root/arm/"complete.json")["parameters"] if (root/arm/"complete.json").exists() else None
        for ds in DATA:
            path=root/arm/(ds+"_322.json")
            if not path.exists():
                cells.append("pending");complete=False;continue
            row=read(path);results[arm][ds]=row
            base=read(root/"baseline"/(ds+"_322.json"))
            total+=row["counts"][0]-base["counts"][0]
            cells.append(f"{row['counts'][0]}/{row['queries']} ({row['recall'][0]:.4f}%)")
            with np.load(path.with_suffix(".npz")) as z:
                assert z["hits"].sum(0).tolist()==row["counts"]
                hits[arm][ds]=z["hits"].copy()
        lines.append(f"| {arm} | {param/1e6 if param is not None else 'pending'} | "+" | ".join(cells)+f" | {total if complete else 'pending'} |")
    lines+=["","总命中差为三个不同人口集合计数之和，不是统一准确率。","",
        "## R@1 / R@5 / R@10","","| Model | Dataset | 命中@1/5/10 | 百分比@1/5/10 |","|---|---|---|---|"]
    for arm in ARMS:
        for ds,r in results[arm].items():
            lines.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(v,4) for v in r['recall'][:3]]} |")
    pairs=[("baseline",a) for a in ARMS[1:]]+[("arm_a","arm_ab"),("arm_b","arm_ab"),("arm_ab","arm_ab_loss")]
    lines+=["","## 逐查询首位修复与误伤","","| 参考→候选 | Dataset | wins | losses | net | 精确双侧p |","|---|---|---:|---:|---:|---:|"]
    evidence={}
    for a,b in pairs:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            row=paired(hits[a][ds][:,0],hits[b][ds][:,0])
            lines.append(f"| {a}→{b} | {ds} | {row['win']} | {row['loss']} | {row['net']:+d} | {row['p_two_sided']:.6g} |")
            evidence[a+"->"+b+"_"+ds]=row
    lines+=["","## 活跃度（仅记录）","","| Model | Step | FP32 descriptor L2均值 | 模块相对残差均值 |","|---|---:|---:|---|"]
    for arm in ARMS[1:]:
        for step in (200,4000):
            path=root/arm/f"activity_{step}.json"
            if path.exists():
                row=read(path)
                text=", ".join(f"{n}={v['mean']:.6f}" for n,v in row["residuals"].items())
                lines.append(f"| {arm} | {step} | {row['descriptor_L2_mean']:.6f} | {text} |")
    lines+=["","## 协议与解释边界","",
        "A/B结构沿用modular reuse v3，rho均为.025。完全移除QCM，无DINO内部适配器。官方DINO和BoQ参数冻结且grad为空，保留官方3x3 proj_c。",
        "四臂seed42，4000步共用同一随机地点及逐步视角序列，16地点×4视角，实时280图像，AMP bf16/fp16，lr2e-4，wd.001，warmup200，clip1。",
        "arm_ab和arm_ab_loss网络及初值逐元素一致。后者仅增加.5*relu(.10+hardNegative-hardPositive)，该附加项死区梯度严格为零。MS采用50m过滤，新增margin采用25m。",
        "基线复用已验证的7264/6385/694及完整原始查询结果。全部文件/权重/tensor哈希均跳过，直接逐张量核对冻结状态与共同初值。",
        "全部为一个固定种子，各配对p未校正多重比较。第200及4000步活跃度仅记录，无效果停止门槛，无中途公开集挑权重。",
        "单图延迟另见各臂latency.json。共享GPU分时测量不能用于严格速度排序。"]
    if all(len(results[a])==3 for a in ARMS):
        lines+=["","## 最终计数增量",""]
        for arm in ARMS[1:]:
            delta=[results[arm][d]["counts"][0]-results["baseline"][d]["counts"][0] for d in DATA]
            lines.append(f"- {arm} 对BoQ的三集R@1命中差依次为 {delta}。")
        for a,b in (("arm_a","arm_ab"),("arm_b","arm_ab"),("arm_ab","arm_ab_loss")):
            delta=[results[b][d]["counts"][0]-results[a][d]["counts"][0] for d in DATA]
            lines.append(f"- {a}→{b} 的三集净变化为 {delta}。")
    (root/"final_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"paired_results.json").write_text(json.dumps(evidence,indent=2),encoding="utf8")
