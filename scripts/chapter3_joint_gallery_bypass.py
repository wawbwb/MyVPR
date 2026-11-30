"""Measure the effect of C with A and B weights held fixed after joint training."""

import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_gallery as joint

p, v3, v6 = joint.p, joint.v3, joint.v6
OUT = joint.OUT / "bypass"


@torch.inference_mode()
def evaluate(model, arm, choice):
    ds, tag, template, query, gallery, truth, *_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    result = OUT / f"{tag}.json"
    if result.exists():
        return
    values = np.empty_like(template)
    capture = p.public.region.selected_features
    for step, (images, ids) in enumerate(DataLoader(ds, batch_size=4, num_workers=4), 1):
        layers = capture(model, images.cuda())
        enhanced, _ = arm.features(layers)
        values[ids.numpy()] = model.readout(enhanced).cpu().numpy()
        if step == 1 or step % 500 == 0:
            print(tag, "encoded", int(ids[-1])+1, "/", len(ds), flush=True)
    with np.load(joint.OUT/f"{tag}_hits.npz") as source:
        hits = {key: source[key] for key in ("boq", "abc_gallery")}
    hits["bypass_c"] = p.evaluation.compact_evaluate(values[gallery], values[query], truth)[1]
    report = dict(dataset=tag, queries=len(query),
                  versus_boq={k:p.scores(v, hits["boq"]) for k,v in hits.items()},
                  c_effect=p.scores(hits["abc_gallery"], hits["bypass_c"]))
    np.savez_compressed(OUT/f"{tag}_hits.npz", **hits)
    v6.write(result, report)
    print(tag, {k:r["correct"] for k,r in report["versus_boq"].items()}, report["c_effect"], flush=True)


def main(choices):
    os.chdir(ROOT)
    s = p.public.s
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != s.budget.GPU
            or torch.cuda.mem_get_info()[0] < 2100*1024**2):
        raise RuntimeError("Need 2100 MiB free after CUDA initialization")
    torch.cuda.set_per_process_memory_fraction(.072)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    if not choices or not set(choices).issubset(p.DATASETS):
        raise ValueError(f"Select one or more of {tuple(p.DATASETS)}")
    cfg = s.rules.settings(True)
    model = s.intervention.complement.make_adapter(s.rules.author(cfg), .025)
    model.eval().requires_grad_(False)
    model.fusion_layers = (8, 10, 12)
    arm, _, _ = joint.build(model, v6.read(v3.OUT/"recipe.json")["tau"])
    checkpoint = torch.load(joint.OUT/"training.pt", weights_only=True, map_location="cpu")
    assert checkpoint["step"] == joint.STEPS
    arm.load_state_dict(checkpoint["weights"])
    arm.eval()
    del checkpoint
    OUT.mkdir(exist_ok=True)
    for choice in choices:
        evaluate(model, arm, choice)


if __name__ == "__main__":
    main(sys.argv[1:])
