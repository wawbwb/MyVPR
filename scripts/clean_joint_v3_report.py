"""Write all stages, factorials, coverage and full post-gate public results."""
import json
from scripts.train_light_abc_vpr import read


def report(root):
    lines=["# Clean joint v3","",f"当前阶段 {read(root/'status.json')['phase']}","",
           "哈希校验依用户后续指令全部跳过，采用文件元数据和逐张量比较。",""]
    for stage in ("pilot_a","pilot_bc"):
        file=root/stage/"gsv.json"
        if not file.exists():continue
        lines += [f"## {stage}","", "| 网格 | 模型 | R@1 | boundary256 | worst154 | own-AB cosine |",
                 "|---|---|---:|---:|---:|---:|"]
        for grid,rows in read(file).items():
            for n,r in rows.items():
                lines.append(f"| {grid} | {n} | {r['r1']} | {r['boundary256_margin']:.8f} | {r['worst10_margin']:.8f} | {r.get('own_ab_cosine_distance','')} |")
        gate=root/stage/"gate.json"
        if gate.exists():lines += ["","预设门槛原始判定","",json.dumps(read(gate),ensure_ascii=False,indent=2)]
    fact=root/"pilot_a/factorial.json"
    if fact.exists():
        lines += ["","## A×损失 2×2条件效应","","| 网格 | 指标 | CRG-MLGA/KL | CRG-MLGA/OneWay | OneWay-KL/MLGA | OneWay-KL/CRG | 交互 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for grid,metrics in read(fact).items():
            for k,v in metrics.items():lines.append(f"| {grid} | {k} | "+" | ".join(f"{x:+.8f}" for x in v.values())+" |")
    lines += ["","## 训练覆盖","","| 目录 | 步数 | 累计地点数 |","|---|---:|---:|"]
    for p in root.rglob("complete.json"):
        if "/attempts/" in str(p):continue
        data=read(p)
        if "coverage" in data:lines.append(f"| {p.parent.relative_to(root)} | {data['step']} | {data['coverage']} |")
    public=list((root/"formal/evaluation").glob("*.json"))
    for path in sorted(public):
        data=read(path)
        lines += ["",path.stem,"","| 模型 | R@1/5/10/20命中 |","|---|---|"]
        for n,r in data["results"].items():lines.append(f"| {n} | {r['counts']} |")
        for pair,r in data["paired"].items():lines.append(f"\n{pair} 修复{r['win']}，损伤{r['loss']}，p={r['p_two_sided']:.6g}。")
    text="\n".join(lines)+"\n"
    (root/"review.md").write_text(text,encoding="utf8")
    if len(public)==6:
        # All current public evaluations are complete before reading history.
        import numpy as np
        extra=[]
        archive={}
        for p in sorted(public):
            result=read(p)["results"]
            previous=read(root.parent/"chapter3_light_abc_v4/formal/evaluation"/p.name)["results"]
            for suffix in ("","_ema"):
                seeds=[result[f"abc{s}{suffix}"]["counts"][0] for s in (42,43,44)]
                old=np.mean([previous[f"abc{s}{suffix}"]["counts"][0] for s in (42,43,44)])
                extra.append(f"- {p.stem} {suffix or 'online'} 三种子 {seeds}，均值{np.mean(seeds):.3f}，对BoQ {np.mean(seeds)-result['boq']['counts'][0]:+.3f}，对light v4 {np.mean(seeds)-old:+.3f}。")
            staged={"pitts-val_322":7276.33,"pitts-test_322":6395.33,"msls-val_322":695.67}.get(p.stem)
            if staged:
                mean=np.mean([result[f"abc{s}"]["counts"][0] for s in (42,43,44)])
                extra.append(f"- {p.stem} 对历史分阶段在线均值{staged}差 {mean-staged:+.3f}。")
            for v,sub in ((1,"selected/evaluation"),(2,"evaluation")):
                oldpath=root.parent/f"chapter3_joint_unified_v{v}"/sub/p.name
                if oldpath.exists():
                    old=read(oldpath);archive[f"v{v}_{p.stem}"]=old
                    extra += [f"\nunified_v{v} {p.stem} 原始报告",json.dumps(old,ensure_ascii=False)]
        from scripts.train_light_abc_vpr import write
        write(root/"historical_comparison.json",archive)
        text+="\n## 历史协议描述性对比\n\n"+"\n".join(extra)
    text+="\n固定边界集合由冻结BoQ确定，1536查询事件复用512张图像。KL过强、采样稀释及方向斜率的解释均为待实验验证假设。\n"
    (root/"checked_final_analysis.md").write_text(text,encoding="utf8")
