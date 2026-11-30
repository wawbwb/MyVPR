"""Current and final results for shared-data differential-LR BoQ finetuning."""
import json
import numpy as np
from scripts.train_light_abc_vpr import paired
ARMS=("baseline","arm_boq_ft","arm_boq_a","arm_boq_ab","arm_boq_ab_loss")
DATA=("pitts-val","pitts-test","msls-val")
def read(path):return json.loads(path.read_text())

def build_report(root):
    results={};hits={}
    lines=["# Unfreeze BoQ v1","","DINOv2完全冻结；每臂从官方BoQ副本开始协同微调，seed42、2000步、warmup100。","",
       "| Model | 可训练参数(M) | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | ΔBoQ总命中 |",
       "|---|---:|---|---|---|---:|"]
    for arm in ARMS:
        results[arm]={};hits[arm]={};cells=[];net=0;complete=True
        path=root/arm/"complete.json"
        params=0 if arm=="baseline" else read(path)["parameters"] if path.exists() else None
        for ds in DATA:
            p=root/arm/(ds+"_322.json")
            if not p.exists():cells.append("pending");complete=False;continue
            r=read(p);results[arm][ds]=r
            with np.load(p.with_suffix(".npz")) as z:
                assert z["hits"].sum(0).tolist()==r["counts"]
                hits[arm][ds]=z["hits"].copy()
            cells.append(f"{r['counts'][0]}/{r['queries']} ({r['recall'][0]:.4f}%)")
            net+=r["counts"][0]-read(root/"baseline"/(ds+"_322.json"))["counts"][0]
        lines.append(f"| {arm} | {params/1e6 if params is not None else 'pending'} | "+" | ".join(cells)+f" | {net if complete else 'pending'} |")
    lines += ["","三集净命中之和不代表统一准确率。","",
        "## R@1/5/10","","| Model | Dataset | 命中@1/5/10 | 百分比@1/5/10 |","|---|---|---|---|"]
    for arm in ARMS:
        for ds,r in results[arm].items():lines.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(x,4) for x in r['recall'][:3]]} |")
    lines+=["","## 配对翻盘","","| 参考→候选 | Dataset | wins | losses | net | 精确双侧p |","|---|---|---:|---:|---:|---:|"]
    pairs=[("baseline",a) for a in ARMS[1:]]+list(zip(ARMS[1:-1],ARMS[2:]))
    all_pairs={}
    for a,b in pairs:
        for ds in DATA:
            if ds not in hits[a] or ds not in hits[b]:continue
            r=paired(hits[a][ds][:,0],hits[b][ds][:,0]);all_pairs[a+"->"+b+"_"+ds]=r
            lines.append(f"| {a}→{b} | {ds} | {r['win']} | {r['loss']} | {r['net']:+d} | {r['p_two_sided']:.6g} |")
    lines+=["","## 活跃度与BoQ漂移（仅记录）","","| Model | Step | descriptor L2均值 | BoQ参数相对L2变化 | 残差占比均值 |",
           "|---|---:|---:|---:|---|"]
    for arm in ARMS[1:]:
        for step in (200,2000):
            p=root/arm/f"activity_{step}.json"
            if p.exists():
                r=read(p)
                residual=", ".join(f"{n}={v['mean']:.6f}" for n,v in r["residuals"].items()) or "无新增模块"
                lines.append(f"| {arm} | {step} | {r['descriptor_L2_mean']:.6f} | {r['boq_relative_L2_drift']:.8f} | {residual} |")
    lines+=["","## 协议","",
        "DINO及冻结教师BoQ.requires_grad=False且grad=None。每个学生BoQ全部requires_grad=True，含proj_c/两BoQBlock/fc；lr1e-5/wd1e-4。A/B为lr2e-4/wd1e-3，rho均.05。",
        "学生BoQ与教师不共享参数存储，各臂从头开始。两个AB臂网络和初值逐元素一致，视角和地点序列相同。没有QCM和SMA。",
        "全部seed42，2000步，warmup100+余弦到0，clip1，BF16/FP16，实时280训练16x4，4图分块64图共同损失，严格仅评测末步322三集。",
        "基础损失MS+.02平方L2锚定，MS过滤50m。最后一臂新增.5*ReLU(.10+hardNegative-hardPositive)，margin过滤25m，死区零梯度仅指附加项。",
        "教师描述子来自独立冻结官方模型的同批图像。所有文件/权重/源码/历史目录及tensor哈希均跳过，仍做直接张量一致性和梯度校验。官方3x3 proj_c保持结构。",
        "第200和2000步FP32活跃度只记录不中断，BoQ漂移为全部学生聚合器参数相对初始官方参数的整体L2比值。",
        "基线复用已验证7264/6385/694及原始hits。单种子实验，不按公开集选步数或种子；p值未校正多重比较。"]
    (root/"final_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"paired_results.json").write_text(json.dumps(all_pairs,indent=2),encoding="utf8")
