"""Focused loss, allocation, initialization and hybrid-plan checks."""
import os,sys
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.clean_joint_v3_objective import ObjectiveV3
from scripts.clean_joint_v2_mining import ObjectiveV2
from scripts.clean_joint_v3_hybrid import hybrid_plan
from scripts.clean_joint_v3_gates import select_a,select_bc
from src.models.clean_joint_vpr_v3 import CleanRBRAv3
from src.models.light_abc_vpr import MLGA
from src.models.clean_joint_vpr import CleanCRG
from scripts.train_light_abc_vpr import write


def run():
    os.chdir(ROOT);torch.set_num_threads(2);torch.manual_seed(42)
    assert torch.cuda.is_available()
    labels=torch.arange(8,device="cuda")//4
    pos=(labels[:,None]==labels)&~torch.eye(8,device="cuda",dtype=torch.bool)
    neg=labels[:,None]!=labels
    ref=torch.nn.functional.normalize(torch.randn(8,32,device="cuda"),dim=1)
    z=torch.nn.functional.normalize(ref+.05*torch.randn_like(ref),dim=1).requires_grad_()
    output=dict(z_ab=z,z_abc=z)
    old=ObjectiveV2()(output,ref,labels,pos,neg)[0]
    new=ObjectiveV3("kl_v2")(output,ref,labels,pos,neg)[0]
    assert torch.equal(old,new)
    for mode in ("kl_v2","oneway"):
        loss,metrics=ObjectiveV3(mode)(output,ref,labels,pos,neg)
        assert torch.isfinite(loss)
        grad=torch.autograd.grad(loss,z,retain_graph=True)[0];assert torch.isfinite(grad).all()
    assert sum(p.numel() for p in MLGA().parameters())==164992
    assert sum(p.numel() for p in CleanCRG().parameters())==1229698
    worst=0.
    for grid in (20,23):
        b=CleanRBRAv3(True).cuda()
        with torch.no_grad():
            last=torch.randn(2,768,grid,grid,device="cuda")
            for amp in (0.,1e-4,1.,100.):
                raw=torch.randn_like(last)*amp;delta,base=b(last,raw)
                den=base.flatten(1).norm(dim=1)
                error=((delta.flatten(1).norm(dim=1)-den).abs()/den.clamp_min(1e-30)).max().item()
                worst=max(worst,error);assert error<1e-6
    import scripts.clean_joint_v3_hybrid as h
    original=h.plan_balanced
    margin=np.arange(4096,dtype=float)
    rival=np.array([[(i+j+1)%4096 for j in range(16)] for i in range(4096)])
    h.plan_balanced=lambda *args,**kwargs:dict(margins=margin,rivals=rival,hardest_view=np.ones(4096))
    plan=[dict(places=list(range(i%4000,i%4000+16)),size=23) for i in range(1536)]
    first=hybrid_plan(None,None,None,None,plan,0)
    assert first["batches"]==[r["places"] for r in plan[:256]]
    later=hybrid_plan(None,None,None,None,plan,1)
    for row,batch,pairs in zip(plan[256:512],later["batches"],later["pairs"]):
        assert batch[:12]==row["places"][:12] and len(set(batch))==16
        assert [p[0] for p in pairs]==sorted(batch[:12])[:4]
        used=list(batch[:12])
        for anchor,r in pairs:
            assert r==next(x for x in rival[anchor] if x not in used);used.append(r)
    h.plan_balanced=original
    from copy import deepcopy
    high={"boq":dict(r1=1503,boundary256_margin=.067,worst10_margin=.03)}
    low={"boq":dict(r1=1505,boundary256_margin=.06,worst10_margin=.02)}
    for name in ("a_mlga_kl","a_crg_kl","a_mlga_oneway","a_crg_oneway"):
        high[name]=dict(r1=1504,boundary256_margin=.069,worst10_margin=.04)
        low[name]=dict(r1=1504,boundary256_margin=.065,worst10_margin=.03)
    assert select_a({"23":high,"20":low})["passed"]
    broken=deepcopy(high)
    for n in broken:
        if n!="boq":broken[n]["boundary256_margin"]=.068
    assert not select_a({"23":broken,"20":low})["passed"]
    write(ROOT/"logs/chapter3_clean_joint_v3/protocol_checks.json",dict(passed=True,
        loss_matches_v2=True,loss_gradients_finite=True,allocation_max_error=worst,hybrid_rules_verified=True,
        a_gate_rejects_weak_boundary=True,hash_checks=False))
    print("V3 PROTOCOL CHECKS PASSED",flush=True)

if __name__=="__main__":run()
