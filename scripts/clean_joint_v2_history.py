"""Descriptive historical comparison, called only after six public results."""
import numpy as np
from scripts.train_light_abc_vpr import read,write


def compare(root):
    folder=root/"formal/evaluation"
    if len(list(folder.glob("*.json")))!=6:return []
    gate=read(root/"pilot/gate.json")
    assert gate["passed"]
    lines=["","历史对比基于各自原训练协议，具体原始统计见 historical_public_reference.json。",""]
    archive={}
    for path in sorted(folder.glob("*.json")):
        data=read(path)["results"];base=data["boq"]["counts"][0]
        v4=read(root.parent/"chapter3_light_abc_v4/formal/evaluation"/path.name)["results"]
        for suffix in ("","_ema"):
            seeds=[data[f"abc{s}{suffix}"]["counts"][0] for s in (42,43,44)]
            old=np.mean([v4[f"abc{s}{suffix}"]["counts"][0] for s in (42,43,44)])
            lines.append(f"- {path.stem} {suffix or 'online'}，ABC三种子 {seeds}，均值 {np.mean(seeds):.3f}，相对BoQ {np.mean(seeds)-base:+.3f}，相对light v4 {np.mean(seeds)-old:+.3f}。")
        staged={"pitts-val_322":7276.33,"pitts-test_322":6395.33,"msls-val_322":695.67}.get(path.stem)
        if staged is not None:
            mean=np.mean([data[f"abc{s}"]["counts"][0] for s in (42,43,44)])
            lines.append(f"- {path.stem} 相对历史分阶段在线均值 {staged} 的命中差 {mean-staged:+.3f}。")
        for version,sub in ((1,"selected/evaluation"),(2,"evaluation")):
            oldpath=root.parent/f"chapter3_joint_unified_v{version}"/sub/path.name
            if oldpath.exists():
                raw=read(oldpath);archive[f"unified_v{version}_{path.stem}"]=raw
                # Keep the original schema when old experiments use a
                # different arm naming convention, avoiding model mismatch.
                results=raw.get("results",{})
                for name,row in results.items():
                    if isinstance(row,dict) and isinstance(row.get("counts"),list):
                        lines.append(f"- unified_v{version} {path.stem} {name} 原始R@1命中 {row['counts'][0]}。")
    write(root/"historical_public_reference.json",archive)
    return lines
