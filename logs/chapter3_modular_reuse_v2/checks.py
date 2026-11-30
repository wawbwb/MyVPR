"""Direct tensor checks and FP32 residual/descriptor activity diagnostics."""
import importlib.util
import numpy as np
import torch


def verify_common_initialization(official):
    from experiment import ARMS,OUT,ROOT,load_adapter,seed,write
    spec=importlib.util.spec_from_file_location("previous_modular_model",ROOT/"logs/chapter3_modular_reuse_v1/model.py")
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    seed();old=previous.ModularReuse("arm_a").a.state_dict()
    baseline={}
    params={}
    for arm in ARMS:
        model=load_adapter(arm)
        parts={}
        for n,p in model.named_parameters():
            module=n.split(".")[0]
            if n in baseline:assert torch.equal(p.cpu(),baseline[n]),(arm,n)
            else:baseline[n]=p.detach().cpu().clone()
            parts[module]=parts.get(module,0)+p.numel()
        if model.a is not None:
            assert all(torch.equal(v.cpu(),old[k]) for k,v in model.a.state_dict().items())
        params[arm]=parts
        if arm=="arm_b":assert parts["b"]==398080
        if arm=="arm_c":assert parts["c"]==108288
        print("INDEPENDENT PARAMETERS",arm,parts,flush=True)
        del model
    write(OUT/"initialization.json",dict(passed=True,common_modules_equal=True,CCF_exact_v1=True,
        parameters=params,independent_SMA=4,independent_QCM=2))


@torch.no_grad()
def activity_check(model,arm,images,official,directory):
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
    result=dict(step=200,precision="fp32",batch_images=len(images),
        descriptor_L2_mean=float(np.mean(shifts)),descriptor_L2_max=float(max(shifts)),
        residuals={n:dict(relative_L2_mean=float(np.mean(v)),relative_L2_max=float(max(v))) for n,v in ratios.items()})
    for n,stats in result["residuals"].items():
        cap=.05 if n=="a" else .0125 if n.startswith("b.") else .025
        assert stats["relative_L2_max"]<=cap+1e-6,(n,stats)
    result["passed"]=arm!="arm_c" or result["descriptor_L2_mean"]>1e-3
    result["threshold_is_diagnostic_only"]=True
    write(directory/"activity_200.json",result)
    for m in modules.values():m.record=False
    model.train(was_training)
    print("ACTIVITY200",arm,result,flush=True)
    # User override: retain threshold result as a diagnostic, continue training.
