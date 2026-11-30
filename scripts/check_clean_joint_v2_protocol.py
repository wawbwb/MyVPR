"""Regression checks for coverage, loss masks, and preregistered gates."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from copy import deepcopy
from scripts.clean_joint_v2_batches import balanced_batches
from scripts.clean_joint_v2_mining import ObjectiveV2
from scripts.clean_joint_v2_eval import select
from scripts.train_light_abc_vpr import write


def run():
    os.chdir(ROOT)
    margin=np.linspace(-.2,.5,4096)
    rival=np.array([[(i+j+1)%4096 for j in range(16)] for i in range(4096)])
    batches=[balanced_batches(margin,rival,42,b) for b in range(6)]
    assert max(batches[0]["weights"])/min(batches[0]["weights"])<17
    for b in batches:
        arr=np.asarray(b["batches"])
        assert all(len(set(row))==16 for row in arr)
        assert len(set(arr[:,:12].flatten()))==3072
        for row in arr:
            for index in (12,14):
                assert row[index+1]==next(n for n in rival[row[index]] if n not in row[:index+1])
    assert len(set(np.concatenate([np.asarray(b["batches"])[:,:12].flatten() for b in batches])))==4096
    torch.manual_seed(42)
    obj=ObjectiveV2()
    z=torch.nn.functional.normalize(torch.randn(8,16,device="cuda"),dim=1).requires_grad_()
    labels=torch.arange(8,device="cuda")//4
    pos=(labels[:,None]==labels)&~torch.eye(8,device="cuda",dtype=torch.bool)
    neg=labels[:,None]!=labels
    loss,stats=obj.branch(z,z.detach(),labels,pos,neg,.08)
    ms=obj.ms(z,labels,obj.miner(z,labels))
    torch.testing.assert_close(loss,ms,atol=2e-7,rtol=1e-5)
    loss.backward();assert torch.isfinite(z.grad).all()
    data={}
    for grid in ("23","20"):
        row=dict(r1=1500,boundary256_margin=.1,worst10_margin=.03,
                 safety_vs_a=dict(rate=0.),safety_vs_selected_ab=dict(rate=0.),safety_vs_own_ab=dict(rate=0.),
                 own_ab_cosine_distance=.001)
        group={"boq":deepcopy(row)}
        for p in ("s","m"):
            for n,delta in (("a",.002),("ab",.002),("abc_own_ab",.002),("abc",.003)):
                group[p+"_"+n]=deepcopy(row);group[p+"_"+n]["boundary256_margin"]+=delta
        data[grid]=group
    assert select(data)["passed"]
    broken=deepcopy(data);broken["23"]["s_abc"]["safety_vs_own_ab"]["rate"]=.02
    assert not select(broken)["groups"]["s"]["passed"]
    broken=deepcopy(data);broken["23"]["s_abc"]["boundary256_margin"]=broken["23"]["s_abc_own_ab"]["boundary256_margin"]
    assert not select(broken)["groups"]["s"]["passed"]
    broken=deepcopy(data);broken["20"]["s_ab"]["r1"]-=1
    assert not select(broken)["groups"]["s"]["passed"]
    write(Path("logs/chapter3_clean_joint_v2/protocol_checks.json"),dict(passed=True,
        cycles=6,base_per_cycle=3072,training_coverage=4096,
        max_sampling_ratio=float(max(batches[0]["weights"])/min(batches[0]["weights"])),
        loss_finite=True,masked_loss_matches_standard_without_GPS_ambiguity=True,gate_rejections_verified=True))
    print("PROTOCOL CHECKS PASSED",flush=True)


if __name__=="__main__":run()
