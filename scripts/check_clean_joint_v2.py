"""GPU operator and architecture verification only; no experiment training."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json,hashlib
import numpy as np
import torch
from src.models.clean_joint_vpr_v2 import CleanRBRAv2,CleanJointVPRv2
from src.models.clean_joint_vpr import CleanCRG,CleanDRA
from src.models.official_boq import load_official
from src.models.light_abc_vpr import frozen_readout
from scripts.train_light_abc_vpr import tensor_hash,write

def run():
    os.chdir(ROOT)
    out=ROOT/"logs/chapter3_clean_joint_v2"
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 8*1024**3
    results={}
    for grid in (20,23):
        last=torch.randn(2,768,grid,grid,device="cuda")
        net=CleanRBRAv2(True).cuda()
        for amp in (0.,1e-4,1.,100.):
            raw=torch.randn_like(last)*amp
            with torch.no_grad():
                delta,base=net(last,raw)
                denom=base.flatten(1).norm(dim=1)
                err=((delta.flatten(1).norm(dim=1)-denom).abs()/denom.clamp_min(1e-30)).max().item()
                assert err<1e-6 and torch.isfinite(delta).all()
                assert (base.norm(dim=1) <= .025*last.norm(dim=1)+1e-6).all()
                results[f"energy_{grid}_{amp}"]=err
        raw=torch.zeros_like(last,requires_grad=True)
        _,base=net(last,raw)
        derivative=torch.autograd.grad(base.sum(),raw)[0]
        expect=.20*last.norm(dim=1,keepdim=True)*(768**-.5)
        torch.testing.assert_close(derivative,expect.expand_as(last))
    del net,raw,last,base,delta
    visual=load_official(".cache/boq_official_v1",str(Path.home()/".cache/torch/hub/facebookresearch_dinov2_main"),"cuda")
    before=tensor_hash(visual)
    torch.manual_seed(42)
    model=CleanJointVPRv2(visual.aggregator,"abc").cuda()
    torch.manual_seed(42)
    original=CleanCRG().cuda()
    for key,value in original.state_dict().items():
        assert torch.equal(value,model.a.state_dict()[key])
    assert sum(p.numel() for p in model.a.parameters())==1229698
    assert sum(p.numel() for p in model.c.parameters())==140674
    results["parameters"]=sum(p.numel() for p in model.parameters())
    del original
    layers=tuple(torch.from_numpy(np.array(np.load(
        f"logs/chapter3_joint_unified_v2/gsv/23/l{k}.npy",mmap_mode="r")[:2],copy=True)).cuda().float() for k in (8,10,12))
    with torch.no_grad():
        output=model(layers,visual.aggregator,True)
        ref=frozen_readout(visual.aggregator,layers[-1])
        assert output["raw"].count_nonzero()==0
        for key in ("z_ab","z_abc"):
            err=(output[key]-ref).abs().max().item()
            assert err<1e-6
            results[key+"_zero_error"]=err
    # A fixed linear functional checks gradient paths only. Its two updates
    # are discarded and never used as experimental optimizer/loss settings.
    direction=torch.randn_like(ref)
    health=[]
    for step in (1,2):
        model.zero_grad(set_to_none=True)
        output=model(layers,visual.aggregator,True)
        loss=(output["z_ab"]*direction).sum()+(output["z_abc"]*direction).sum()
        loss.backward()
        row={}
        for name,p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
            row[name]=p.grad.abs().max().item()
            if step==2 and name.endswith("weight"):assert row[name]>0,name
        health.append(row)
        with torch.no_grad():
            for p in model.parameters():p.add_(p.grad,alpha=-.01)
    with torch.no_grad():
        output=model(layers,visual.aggregator,True)
        direct=frozen_readout(visual.aggregator,layers[-1]+output["delta"])
        assert torch.equal(direct,output["z_ab"])
    results["own_ab_exact"]=True
    assert tensor_hash(visual)==before
    results["official_tensor_hash"]=before
    results["gradients"]=health
    results["sources"]={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
        ("src/models/clean_joint_vpr_v2.py","src/models/clean_joint_vpr.py","scripts/check_clean_joint_v2.py")}
    results["passed"]=True
    write(out/"architecture_checks.json",results)
    print(json.dumps({k:v for k,v in results.items() if k!="gradients"}),flush=True)

if __name__=="__main__":run()