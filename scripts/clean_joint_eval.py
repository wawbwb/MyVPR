"""GSV gates and post-gate public evaluation for clean joint v1."""
from pathlib import Path
import numpy as np
import torch
from scripts.clean_joint_mining import read_maps
from scripts.train_light_abc_v3 import all_galleries, summaries
from scripts.train_light_abc_vpr import read, write, sha, summarize
from src.models.light_abc_vpr import frozen_readout


@torch.inference_mode()
def heldout(agg, banks, models, out):
    result = {}
    for grid in (23, 20):
        bank = banks[grid]
        raws = {}
        for name, model in {"boq": None, **models}.items():
            scores = np.empty((16896, 12288), np.float32)
            for start in range(0, len(scores), 16):
                maps = read_maps(bank, slice(start, start + 16))
                z = frozen_readout(agg, maps[-1]) if model is None else model(maps, agg)
                scores[start:start+16] = z.cpu().numpy()
            raws[name] = all_galleries(scores, bank[1])
            del scores
            print("GSV", grid, name, flush=True)
        boq, a, ab = (raws[n] for n in ("boq","a_pilot","ab_pilot"))
        errors = (~boq["hits"][:, 0]) | (~ab["hits"][:, 0])
        result[str(grid)] = rows = {}
        for name,v in raws.items():
            row = summaries(v, boq, a, ab)
            gains = v["margin"] - ab["margin"]
            for label, mask in (("union", errors), ("boq", ~boq["hits"][:, 0]), ("ab", ~ab["hits"][:, 0])):
                row["error_" + label] = dict(count=int(mask.sum()), gain=float(gains[mask].mean()) if mask.any() else None)
            for ref_name, ref in (("a", a), ("ab", ab)):
                safe = ref["margin"] > 0
                row["cross_zero_vs_"+ref_name] = float((v["margin"][safe] <= 0).mean())
                old, new = ref["hits"][:, 0], v["hits"][:, 0]
                row["flips_vs_"+ref_name] = [int((~old & new).sum()), int((old & ~new).sum())]
            rows[name] = row
        arrays = {name+"_"+k:x for name,v in raws.items() for k,x in v.items()}
        np.savez_compressed(out/f"gsv_{grid}.npz", **arrays, error_union=errors,
                            boundary256=np.argsort(boq["margin"],kind="stable")[:256])
    write(out/"gsv.json", result)
    return result


def gates(rows):
    high, low = rows["23"], rows["20"]
    boq, a, ab = (high[n] for n in ("boq","a_pilot","ab_pilot"))
    check_a = dict(r1=a["r1"] >= boq["r1"], boundary=a["boundary256_margin"] > boq["boundary256_margin"])
    check_b = dict(r1_23=ab["r1"] >= a["r1"], r1_20=low["ab_pilot"]["r1"] >= low["a_pilot"]["r1"],
                   boundary=ab["boundary256_margin"] >= a["boundary256_margin"],
                   safety=all(g["ab_pilot"]["safety_vs_a"]["rate"] <= .01 for g in (high,low)))
    candidates = {}
    for arm,mode in (("abc_shared","shared"),("abc_query","query_specific")):
        h,l = high[arm],low[arm]
        gain = h["error_union"]["gain"]
        checks = dict(r1_23=h["r1"] >= ab["r1"], r1_20=l["r1"] >= low["ab_pilot"]["r1"],
                      r1_boq=h["r1"] >= boq["r1"], boundary=h["boundary256_margin"] > ab["boundary256_margin"],
                      error_gain=gain is not None and gain > .001,
                      safety=all(g[arm]["safety_vs_selected_ab"]["rate"] <= .015 for g in (high,low)))
        score = h["boundary256_margin"] + .5*l["boundary256_margin"] + .5*gain if gain is not None else None
        candidates[mode] = dict(checks=checks, passed=all(checks.values()), score=score)
    eligible = [m for m,x in candidates.items() if x["passed"]]
    passed = all(check_a.values()) and all(check_b.values()) and bool(eligible)
    selected = max(eligible, key=lambda m:candidates[m]["score"]) if passed else None
    return dict(a=check_a,b=check_b,c=candidates,passed=passed,selected_c_mode=selected)


def report(root):
    state = read(root/"status.json")
    lines = ["# Clean joint v1", "", "当前阶段 " + state["phase"], ""]
    pilot = root/"pilot"
    if (pilot/"gate.json").exists():
        gs, gate = read(pilot/"gsv.json"), read(pilot/"gate.json")
        lines += ["## GSV 留出结果", "", "| 网格 | 模型 | R@1 /1536 | 边界256 | 最难154 | 错例间隔增量（对AB） | 修复/损伤（对AB） | 安全退化率（对AB） |",
                  "|---|---|---:|---:|---:|---:|---|---:|"]
        for grid,metrics in gs.items():
            for name,m in metrics.items():
                gain=m["error_union"]["gain"]
                lines.append(f"| {grid} | {name} | {m['r1']} | {m['boundary256_margin']:.7f} | {m['worst10_margin']:.7f} | {gain} | {m['flips_vs_ab']} | {m['safety_vs_selected_ab']['rate']:.4%} |")
        lines += ["",f"逐级放行结果为 {gate['passed']}，选定模式为 {gate['selected_c_mode']}。"]
        for stage,conditions in [("A",gate["a"]),("B",gate["b"])]+[(k,v["checks"]) for k,v in gate["c"].items()]:
            failed = ", ".join(k for k,v in conditions.items() if not v)
            lines.append(f"- {stage} 未满足项为 {failed or '无'}。")
    diagnosis = ["# 结果复核", "", "当前阶段 " + state["phase"], "",
                 "单臂单次联合反向传播。每次刷新仅使用 4096 个训练地点。每个模型依自身当前描述子构批，跨臂差异同时包含组批轨迹的变化。",
                 "安全退化使用参考间隔为正且下降超过 0.008 的比例。错例间隔增量以独立 AB 为参照，集合为 BoQ 或 AB 检索首位错误的事件。逐查询翻盘另列。"]
    if (pilot/"gate.json").exists():
        for g,metrics in gs.items():
            for n in ("abc_shared","abc_query"):
                m=metrics[n]
                diagnosis.append(f"- grid{g} {n} 的 BoQ 错例、AB 错例与并集的间隔变化分别为 {m['error_boq']}、{m['error_ab']}、{m['error_union']}。")
        diagnosis += ["", "固定集合来自 128 个留出地点的 512 张图像。正的平均间隔变化不能单独证明首位纠错。"]
        if not gate["passed"]:
            diagnosis += ["", "预注册门槛未通过，本轮到此停止。公开集泛化、280 MSLS 和历史分阶段差距均未验证。"]
    public = root/"formal/evaluation"
    files = sorted(public.glob("*.json")) if public.exists() else []
    if files:
        assert gate["passed"]
        lines += ["","## 公开集固定末步结果","","| 数据/尺度 | 模型 | R@1 | R@5 | R@10 | R@20 | R@1命中 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
    for path in files:
        data=read(path)
        for name,row in data["results"].items():
            lines.append("| "+path.stem+" | "+name+" | "+" | ".join(f"{x:.4f}%" for x in row["recall"])+f" | {row['counts'][0]} |")
        for pair,row in data["paired"].items():
            lines.append(f"\n{path.stem} {pair} 修复 {row['win']}，损伤 {row['loss']}，双侧 p={row['p_two_sided']:.6f}。")
        if len(files)==6:
            old=read(root.parent/"chapter3_light_abc_v4/formal/evaluation"/path.name)["results"]
            r=data["results"]
            for suffix in ("","_ema"):
                vals=[r[f"abc{s}{suffix}"]["counts"][0] for s in (42,43,44)]
                prior=np.mean([old[f"abc{s}{suffix}"]["counts"][0] for s in (42,43,44)])
                staged={"pitts-val_322":7276.33,"pitts-test_322":6395.33,"msls-val_322":695.67}.get(path.stem)
                diagnosis.append(f"- {path.stem} {suffix or 'online'}，A 对旧 MLGA 的命中差 {r['a42'+suffix]['counts'][0]-old['a42'+suffix]['counts'][0]:+d}。ABC 三种子 {vals}，均值 {np.mean(vals):.2f}，相对 BoQ {np.mean(vals)-r['boq']['counts'][0]:+.2f}，相对 v4 {np.mean(vals)-prior:+.2f}。" + (f" 相对历史分阶段在线均值 {np.mean(vals)-staged:+.2f}。" if staged and not suffix else ""))
    diagnosis += ["", "架构、训练目标和采样同步变化，历史对比反映整套方案的差异。"]
    (root/"review.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"checked_analysis.md").write_text("\n".join(diagnosis)+"\n",encoding="utf8")


@torch.inference_mode()
def public_evaluate(visual, models, directory):
    root = directory.parent
    gate = read(root/"pilot/gate.json")
    assert gate["passed"] and gate["gsv_sha256"] == sha(root/"pilot/gsv.json")
    assert gate["contract_sha256"] == sha(root/"contract.json")
    names = {"a42","ab42","abc42","abc43","abc44"}
    assert set(models) == names | {n+"_ema" for n in names}
    for name in names:
        assert read(directory/name/"complete.json")["step"] == 1536
    from src.models.light_abc_vpr import frozen_readout
    from torchvision import transforms
    from torch.utils.data import DataLoader
    from src.dataloaders.valid.pittsburgh import PittsburghDataset
    from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
    from src.slgd_layer_protocol import LayerCapture
    capture = LayerCapture(visual.backbone, (8, 10, 12))
    try:
        for size in (322, 280):
            transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                                            transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
            for name, folder, expected in (('pitts-val', 'pitts30k-val', 7608), ('pitts-test', 'pitts30k-test', 6816), ('msls-val', 'msls-val', 740)):
                path = directory/'evaluation'/f'{name}_{size}.json'
                if path.exists(): continue
                dataset = (MapillarySLSDataset if name == 'msls-val' else PittsburghDataset)(Path('datasets')/folder, transform)
                assert dataset.num_queries == expected
                values = {k: np.empty((len(dataset), 12288), np.float32) for k in ('boq', *models)}
                for index, (images, ids) in enumerate(DataLoader(dataset, batch_size=8, num_workers=4)):
                    layers, _ = capture(images.cuda())
                    values['boq'][ids.numpy()] = frozen_readout(visual.aggregator, layers[12]).cpu().numpy()
                    for arm, model in models.items(): values[arm][ids.numpy()] = model(layers, visual.aggregator).cpu().numpy()
                    if index % 200 == 0: print(f'Eval {name}/{size}: {index*8}/{len(dataset)}', flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                summarize(values, np.arange(dataset.num_references, len(dataset)), np.arange(dataset.num_references), dataset.ground_truth, path)
                del values
                print(f'Evaluation complete: {name}/{size}', flush=True)
    finally:
        capture.close()


