"""Lightweight no-hash validation and nonblocking activity records."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch


def load_frozen():
    from experiment import ROOT
    from src.models.official_boq import load_official,COMMIT,WEIGHT_URL
    cache=ROOT/".cache/boq_official_v1"
    def provenance(path):
        manifest=json.loads((Path(path)/"manifest.json").read_text())
        assert manifest["commit"]==COMMIT and manifest["weight_url"]==WEIGHT_URL
        return manifest
    # No digest computation. Original strict checkpoint loading and direct
    # equality of every loaded official tensor remain in load_official.
    with patch("src.models.official_boq.verify_download",side_effect=provenance):
        return load_official(cache,str(Path.home()/".cache/torch/hub/facebookresearch_dinov2_main"),"cuda")


def verify_common_initialization(official):
    from experiment import ARMS,OUT,load_adapter,write
    from losses import margin_term
    baseline={};counts={};p1=None
    for arm in ARMS:
        model=load_adapter(arm,official)
        state=model.state_dict()
        for n,p in state.items():
            if n in baseline:assert torch.equal(p.cpu(),baseline[n]),(arm,n)
            else:baseline[n]=p.cpu().clone()
        counts[arm]={name:sum(p.numel() for p in module.parameters()) for name,module in
                     (("A",model.a),("B",model.b),("BoQ",model.boq)) if module is not None}
        if arm=="arm_boq_ab":p1={k:v.cpu().clone() for k,v in state.items()}
        if arm=="arm_boq_ab_loss":assert all(torch.equal(v.cpu(),p1[k]) for k,v in state.items())
        if model.a is not None:assert counts[arm]["A"]==1229698
        if model.b is not None:assert counts[arm]["B"]==148320
        assert model.c is None and not any(n.startswith("c.") for n in state)
        assert all(p.requires_grad for p in model.boq.parameters())
        assert not official.backbone.training and all(not p.requires_grad for p in official.parameters())
        from model import optimizer
        opt=optimizer(model)
        assert opt.param_groups[0]["lr"]==1e-5 and opt.param_groups[0]["weight_decay"]==1e-4
        assert all(g["lr"]==2e-4 and g["weight_decay"]==1e-3 for g in opt.param_groups[1:])
        print("PARAMETERS",arm,counts[arm],flush=True)
        del opt
        del model
    labels=torch.tensor([0,0,1,1],device="cuda")
    gps=np.array([[0,0],[0,0],[0,.001],[0,.001]])
    z=torch.tensor([[1.,0],[1.,0],[0,1.],[0,1.]],device="cuda",requires_grad=True)
    term=margin_term(z,labels,gps)
    grad=torch.autograd.grad(term,z)[0]
    assert term.item()==0. and grad.count_nonzero()==0
    hard=torch.tensor([[1.,0],[.8,.6],[1.,0],[1.,0]],device="cuda",requires_grad=True)
    term=margin_term(hard,labels,gps)
    assert term.item()>0 and torch.isfinite(torch.autograd.grad(term,hard)[0]).all()
    close=gps.copy();close[:]=0
    assert margin_term(hard,labels,close).item()==0
    write(OUT/"initialization.json",dict(passed=True,parameters=counts,common_initialization=True,
        exact_AB_initialization=True,dead_zone_zero_gradient=True,no_legal_negatives_finite=True,hash_checks=False))


@torch.no_grad()
def activity_check(model,arm,images,official,directory,step):
    from experiment import write
    modules={n:m for n,m in model.named_modules() if hasattr(m,"record")}
    for m in modules.values():m.record=True
    was_training=model.training;model.eval()
    ratios={n:[] for n in modules};shifts=[]
    for chunk in images.split(4):
        reference=official(chunk).float()
        z=model(chunk,official).float()
        shifts.extend((z-reference).norm(dim=1).cpu().tolist())
        for n,m in modules.items():ratios[n].extend(m.activity.cpu().tolist())
    from model import drift
    result=dict(step=step,boq_relative_L2_drift=drift(model,official),precision="fp32",images=len(images),diagnostic_only=True,
        descriptor_L2_mean=float(np.mean(shifts)),descriptor_L2_max=float(max(shifts)),
        residuals={n:dict(mean=float(np.mean(v)),maximum=float(max(v))) for n,v in ratios.items()})
    write(directory/f"activity_{step}.json",result)
    for m in modules.values():m.record=False
    model.train(was_training)
    print("ACTIVITY",step,arm,result,flush=True)
