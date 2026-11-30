"""Finalize RBRA LR from GSV-only screening, then run the fixed full matrix."""
from pathlib import Path
import os
import numpy as np
from scripts import chapter3_joint_unified as core

PARENT=Path("logs/chapter3_joint_unified_v1")
FINAL=PARENT/"selected"
SELECTION=PARENT/"b_gsv_screen/selection.json"

def cached(model):
    directory=PARENT/"gsv"
    info=core.legacy.read(directory/"contract.json")
    assert info["train_count"]==4096 and info["monitor_count"]==128
    assert core.legacy.tensor_hash(model.visual)==info["official_hash"]
    assert core.legacy.read(directory/"progress.json")["cursor"]==4*len(info["places"])
    return (tuple(np.load(directory/f"l{k}.npy",mmap_mode="r") for k in (8,10,12)),
            np.load(directory/"boq.npy",mmap_mode="r"),np.load(directory/"gps.npy",mmap_mode="r"))

def main():
    os.chdir(core.ROOT)
    selection=core.legacy.read(SELECTION)
    rate=float(selection["selected_lr"])
    assert rate==float(min(selection["rates"],key=lambda x:selection["rates"][x]["held_kl"]))
    assert not (PARENT/"evaluation").exists(), "Screening must finish before any public evaluation"
    core.OUT=FINAL
    core.CONFIG={**core.CONFIG,"selected_b_lr":rate,"selection_sha256":core.legacy.sha(SELECTION),
                 "sampling_policy":"shared online sampler driven by abc42",
                 "parent_source":core.legacy.code_hash(Path(core.__file__))}
    core.RATES=(core.RATES[0],rate,core.RATES[2])
    core.cache=cached
    core.__file__=__file__
    core.main()
    from scripts import chapter3_joint_unified_report as report
    report.OUT=FINAL
    report.main()

if __name__=="__main__":
    main()
