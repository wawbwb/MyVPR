"""Rebuild the complete final report from saved counts and query hits only."""
from pathlib import Path
import json,math
import numpy as np
ROOT=Path(__file__).resolve().parent
ARMS=("baseline","p1_a","p1_b","p1_ac","p1_abc","p2_ac_loss")
DATA=("pitts-val","pitts-test","msls-val")

def read(path):return json.loads(path.read_text())
def paired(a,b):
    wins=int((~a&b).sum());loss=int((a&~b).sum());n=wins+loss
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,loss)+1))/2**n) if n else 1.
    return wins,loss,wins-loss,p

def main():
    original=ROOT/"final_report.md"
    archive=ROOT/"report_before_table_fix.md"
    if original.exists() and not archive.exists():archive.write_bytes(original.read_bytes())
    lines=["# Modular reuse v3 最终报告","","两套方案五臂均完成2000步及322三集评测，seed42。所有哈希校验跳过。","",
        "| Model | Params(M) | Latency FP32 ms | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | ΔBoQ总命中 |",
        "|---|---:|---:|---|---|---|---:|"]
    results={};hits={}
    for arm in ARMS:
        results[arm]={};hits[arm]={}
        for ds in DATA:
            result=read(ROOT/arm/(ds+"_322.json"));results[arm][ds]=result
            with np.load(ROOT/arm/(ds+"_322.npz")) as z:
                hits[arm][ds]=z["hits"].copy()
                assert z["hits"].sum(0).tolist()==result["counts"]
        if arm!="baseline":
            rows=[json.loads(x) for x in (ROOT/arm/"train.jsonl").read_text().splitlines()]
            assert [r["step"] for r in rows]==list(range(1,2001))
        param=0 if arm=="baseline" else read(ROOT/arm/"complete.json")["parameters"]
        delay=read(ROOT/arm/"latency.json")["ms_mean"]
        cells=[f"{results[arm][ds]['counts'][0]}/{results[arm][ds]['queries']} ({results[arm][ds]['recall'][0]:.4f}%)" for ds in DATA]
        net=sum(results[arm][ds]["counts"][0]-results["baseline"][ds]["counts"][0] for ds in DATA)
        lines.append(f"| {arm} | {param/1e6:.6f} | {delay:.3f} | "+" | ".join(cells)+f" | {net:+d} |")
    lines+=["","总命中差为三个集合的计数相加，各查询人口不同，不能当作统一准确率。延迟分时测量于共享GPU，基线实测比若干适配模型慢反映负载差异，不能据此声称模块加速。","",
        "## 完整R@1/5/10","","| Model | Dataset | Hits@1/5/10 | Recall@1/5/10 (%) |","|---|---|---|---|"]
    for arm in ARMS:
        for ds,r in results[arm].items():
            lines.append(f"| {arm} | {ds} | {r['counts'][:3]} | {[round(v,4) for v in r['recall'][:3]]} |")
    pairs=[("baseline",a) for a in ARMS[1:]]
    pairs+=list(zip(ARMS[1:-1],ARMS[2:]))+[("p1_a","p1_ac"),("p1_ac","p2_ac_loss")]
    lines+=["","## 逐查询翻盘","","| 参考→候选 | Dataset | 修复 | 误伤 | 净增 | 双侧精确p |","|---|---|---:|---:|---:|---:|"]
    for a,b in pairs:
        for ds in DATA:
            w,l,n,p=paired(hits[a][ds][:,0],hits[b][ds][:,0])
            lines.append(f"| {a}→{b} | {ds} | {w} | {l} | {n:+d} | {p:.6g} |")
    lines+=["","## 第200步FP32活跃度","","| Model | descriptor L2均值 | 各模块残差相对范数均值 |","|---|---:|---|"]
    for arm in ARMS[1:]:
        a=read(ROOT/arm/"activity_200.json")
        detail=", ".join(f"{n}={r['mean']:.6f}" for n,r in a["residuals"].items())
        lines.append(f"| {arm} | {a['descriptor_L2_mean']:.6f} | {detail} |")
    lines+=["","## 分析结论","",
        "完整方案1对BoQ命中差为+5/0/0，没有形成三模块一致累积收益。A单独为+4/+1/0，B单独为0/+4/0。",
        "加入C后AC相对A为+1/-3/0；加入EMA-Res后ABC相对AC为0/+2/0，Pitts-test修复2条、误伤0条，但未超过单独B。",
        "方案2对同结构同初值AC为+2/0/+1，Pitts-test修复2条且误伤2条。说明margin项存在部分开发集正信号，但没有提升本轮测试集首位命中。",
        "P2在Pitts-test R@10为6675，比AC的6673多2条。R@1仍为6383，低于BoQ6385。",
        "B的改进值得保留验证，C仍未显示稳定增量。全部为单种子，各R@1配对检验均未达到.05，不能宣称稳定或显著改进。没有据公开集选择新参数、种子或权重。",
        "A保留完整版anchor和parallel ConditionalComplement，rho=.025。官方proj_c为3x3，保持冻结，EMA-Res插在其输出后。QCM独立两份权重。DINO完全冻结，无SMA。",
        "MS负例GPS过滤50m，新margin项25m。两AC臂同初值同日程，唯一目标差异是.5*relu(.10+hardNegative-hardPositive)。死区零梯度仅指margin附加项。",
        "所有活动性检查仅记录。官方状态直接逐张量核对，grad为None，全程未计算文件或tensor哈希。基线复用已验证官方322结果。"]
    original.write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Final report rebuilt, all2000steps and hits verified")
    for a,b in (("p1_a","p1_ac"),("p1_ac","p2_ac_loss")):
        print(a,b,[(ds,paired(hits[a][ds][:,0],hits[b][ds][:,0])) for ds in DATA])

if __name__=="__main__":main()
