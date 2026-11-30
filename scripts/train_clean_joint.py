"""Registered single-stage training with per-arm online city mining."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
import time
from copy import deepcopy
import numpy as np
import torch
from src.models.clean_joint_vpr import CleanJointVPR, region_pool
from src.models.official_boq import load_official
from src.models.light_abc_vpr import frozen_readout
from scripts.train_light_abc_vpr import read,write,sha,tensor_hash,pack,lr_factor,GPU,CACHE
from scripts.clean_joint_mining import Objective,plan_batches,read_maps
from scripts.clean_joint_eval import heldout,gates,report,public_evaluate
from scripts.audit_clean_joint import audit,inventory

OUT=ROOT/"logs/chapter3_clean_joint_v1"
SOURCES=["src/models/clean_joint_vpr.py","scripts/clean_joint_mining.py","scripts/clean_joint_eval.py",
         "scripts/train_clean_joint.py","scripts/run_clean_joint.py","scripts/audit_clean_joint.py",
         "src/models/conditional_complement.py","src/models/hcen_ablation.py","src/models/hcen_vpr.py"]
PILOT={"a_pilot":("a",None,42),"ab_pilot":("ab",None,42),
       "abc_shared":("abc","shared",42),"abc_query":("abc","query_specific",42)}


def create(agg,spec):
    kind,mode,seed=spec
    torch.manual_seed(seed)
    model=CleanJointVPR(agg,kind,mode).cuda()
    groups=[]
    for module,lr in ((model.a,2.5e-4),(model.b,5e-4),(model.c,4e-4)):
        if module is not None and list(module.parameters()):
            groups.append(dict(params=list(module.parameters()),lr=lr,initial_lr=lr))
    return model,torch.optim.AdamW(groups,weight_decay=.001)


def banks_open(frozen):
    c=read(CACHE/"contract.json")
    assert c["official_hash"]==frozen and c["train_count"]==4096 and c["monitor_count"]==128
    banks={}
    for g in (23,20):
        layers=[np.load(CACHE/str(g)/f"l{k}.npy",mmap_mode="r") for k in (8,10,12)]
        assert all(x.shape==(16896,768,g,g) and not x.flags.writeable for x in layers)
        banks[g]=(layers,np.load(CACHE/str(g)/"gps.npy",mmap_mode="r"))
    return banks,np.load(CACHE/"23/boq.npy",mmap_mode="r")


def train(agg,banks,frozen,spec,name,directory,smoke=False):
    directory.mkdir(parents=True,exist_ok=True)
    model,opt=create(agg,spec)
    ema={k:torch.zeros_like(v) for k,v in model.state_dict().items()}
    checkpoint=directory/"training.pt"
    start=0; schedule=None
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cuda",weights_only=False)
        model.load_state_dict(state["model"]);opt.load_state_dict(state["opt"])
        ema=state["ema"];start=state["step"];schedule=state["schedule"]
        if (directory/"train.jsonl").exists():
            rows=(directory/"train.jsonl").read_text().splitlines()
            tail=[s for s in rows if json.loads(s)["step"]>start]
            if tail:write(directory/f"discarded_{time.time_ns()}.json",tail)
            (directory/"train.jsonl").write_text("\n".join(s for s in rows if json.loads(s)["step"]<=start)+"\n")
    objective=Objective();health=[]
    total=3 if smoke else 1536
    if start==0:
        maps=read_maps(banks[23],slice(0,2))
        with torch.no_grad():
            out=model(maps,agg,True);ref=frozen_readout(agg,maps[-1])
            assert out["raw"].count_nonzero()==0
            for key in ("z_ab","z_abc"):
                if out[key] is not None:assert (out[key]-ref).abs().max()<1e-6
            pooled=region_pool(maps[-1])
            torch.testing.assert_close(pooled,torch.nn.functional.adaptive_avg_pool2d(maps[-1],4))
    with (directory/"train.jsonl").open("a",buffering=1) as log:
        for step in range(start+1,total+1):
            if smoke:places=list(range(16))
            else:
                block=(step-1)//256
                if schedule is None or (step-1)%256==0:
                    tick=time.time()
                    mined=plan_batches(None if step==1 else model,agg,banks[23],frozen,spec[2],block)
                    schedule=mined["batches"]
                    np.savez_compressed(directory/f"mining_{block}.npz",**mined)
                    print(name,"mining",block,"seconds",round(time.time()-tick,1),flush=True)
                places=schedule[(step-1)%256]
            grid=20 if step%4==0 else 23
            maps,labels,pos,neg=pack(banks,places,grid)
            for group in opt.param_groups:group["lr"]=group["initial_lr"]*lr_factor(step)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():ref=frozen_readout(agg,maps[-1])
            out=model(maps,agg,True)
            loss,metrics=objective(out,ref,labels,pos,neg)
            assert torch.isfinite(loss)
            loss.backward()
            if smoke:
                gradients={}
                for n,p in model.named_parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all(),n
                    gradients[n]=p.grad.abs().max().item()
                # Layer weights must unlock together at step2. Softmax common
                # score bias is a null direction and is recorded separately.
                if step>=2:
                    for n,v in gradients.items():
                        if n.endswith("weight") and n!="b.score.2.bias":
                            assert v>0,n
                health.append(dict(step=step,gradients=gradients))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for k,v in model.state_dict().items():ema[k].mul_(.995).add_(v,alpha=.005)
                e0=out["base"].flatten(1).norm(dim=1)
                e1=out["delta"].flatten(1).norm(dim=1)
                err=((e1-e0).abs()/e0.clamp_min(1e-30)).max().item()
                assert err<1e-6
            row=dict(step=step,grid=grid,loss=loss.item(),components=metrics,energy_error=err,grad=norm.item())
            log.write(json.dumps(row)+"\n")
            if step%16==0 or smoke:print(name,row,flush=True)
            if step%32==0 or step==total:
                tmp=checkpoint.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),ema=ema,step=step,schedule=schedule),tmp)
                tmp.replace(checkpoint)
    model.eval()
    average=deepcopy(model)
    average.load_state_dict({k:v/(1-.995**total) for k,v in ema.items()})
    if smoke:write(directory/"gradients.json",health)
    else:
        path=directory/"final.pt"
        if not path.exists():torch.save(dict(online=model.state_dict(),ema=average.state_dict()),path)
    write(directory/"complete.json",dict(step=total,parameters=sum(p.numel() for p in model.parameters())))
    return model,average


def execute(phase):
    os.chdir(ROOT)
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==GPU and torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0]>14000*1024**2
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    assert inventory()==read(OUT/"audit/inventory.json")
    official=load_official(".cache/boq_official_v1",str(Path.home()/".cache/torch/hub/facebookresearch_dinov2_main"),"cuda")
    h=tensor_hash(official);banks,frozen=banks_open(h)
    if phase=="formal":
        gate=read(OUT/"pilot/gate.json")
        assert gate["passed"] and gate["gsv_sha256"]==sha(OUT/"pilot/gsv.json")
        mode=gate["selected_c_mode"]
        specs={"a42":("a",None,42),"ab42":("ab",None,42),
               **{f"abc{s}":("abc",mode,s) for s in (42,43,44)}}
    else:specs=PILOT
    models={}
    for n,spec in specs.items():
        m,e=train(official.aggregator,banks,frozen,spec,n,OUT/phase/n,phase=="smoke")
        models[n]=m
        if phase=="formal":models[n+"_ema"]=e
        del e
    if phase=="pilot":
        metrics=heldout(official.aggregator,banks,models,OUT/"pilot")
        gate=gates(metrics)
        gate.update(gsv_sha256=sha(OUT/"pilot/gsv.json"),contract_sha256=sha(OUT/"contract.json"))
        write(OUT/"pilot/gate.json",gate)
    elif phase=="formal":public_evaluate(official,models,OUT/"formal")
    assert tensor_hash(official)==h
    assert inventory()==read(OUT/"audit/inventory.json")
    write(OUT/phase/"complete.json",dict(official_hash=h,unchanged=True))
