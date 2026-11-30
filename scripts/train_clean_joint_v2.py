"""Shared-trajectory static and balanced-online controlled experiment."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json,time,hashlib
from copy import deepcopy
import numpy as np
import torch
from src.models.clean_joint_vpr_v2 import CleanJointVPRv2
from scripts.clean_joint_v2_mining import ObjectiveV2,plan_balanced
from scripts.train_clean_joint import banks_open
from scripts.train_light_abc_vpr import GPU,read,write,sha,pack,lr_factor,tensor_hash
from src.models.light_abc_vpr import frozen_readout
from src.models.official_boq import load_official

OUT=ROOT/"logs/chapter3_clean_joint_v2"
SCHEDULE=ROOT/"logs/chapter3_joint_unified_v3/shared/main_schedule/contract.json"


def metadata():
    paths=[p for p in (ROOT/"logs").iterdir() if p!=OUT]
    paths += [ROOT/".cache/boq_official_v1",Path.home()/".cache/torch/hub/facebookresearch_dinov2_main"]
    records={}
    for root in paths:
        for p in (root.rglob("*") if root.is_dir() else [root]):
            if p.is_file():
                s=p.stat();records[str(p)]=[s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    return records


def create(agg,kind,seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=CleanJointVPRv2(agg,kind).cuda()
    groups=[]
    for module,lr in ((model.a,2.5e-4),(model.b,5e-4),(model.c,4e-4)):
        params=list(module.parameters()) if module is not None else []
        if params:groups.append(dict(params=params,lr=lr,initial_lr=lr))
    return model,torch.optim.AdamW(groups,weight_decay=.001)


def file_hash(path):
    with open(path,"rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def checked_load(path):
    manifest=read(path.parent/"checkpoint_hash.json")
    assert manifest["sha256"]==file_hash(path)
    return torch.load(path,map_location="cuda",weights_only=False)


def train_group(agg,banks,frozen,specs,directory,regime,driver,smoke=False):
    directory.mkdir(parents=True,exist_ok=True)
    pairs={n:create(agg,*spec) for n,spec in specs.items()}
    models={n:v[0] for n,v in pairs.items()};opts={n:v[1] for n,v in pairs.items()}
    emas={n:{k:torch.zeros_like(v) for k,v in m.state_dict().items()} for n,m in models.items()}
    initial={n:tensor_hash(m) for n,m in models.items()}
    if not (directory/"initial.json").exists():write(directory/"initial.json",initial)
    else:assert read(directory/"initial.json")==initial
    # All adapters share the exact A/B and shared-C initialization of their peers.
    names=list(models)
    for n,m in models.items():
        if specs[n][1]==42:
            first=next(x for x in names if specs[x][1]==42)
            for k,v in models[first].a.state_dict().items():assert torch.equal(v,m.a.state_dict()[k])
    start=0;schedule=None;coverage=set()
    checkpoint=directory/"training.pt"
    if checkpoint.exists():
        state=checked_load(checkpoint);start=state["step"];schedule=state["schedule"]
        coverage=set(state["coverage"])
        for n,m in models.items():
            m.load_state_dict(state["models"][n]);opts[n].load_state_dict(state["optimizers"][n])
        emas=state["ema"]
        for filename in ("train.jsonl","schedule.jsonl"):
            p=directory/filename;rows=p.read_text().splitlines()
            extra=[s for s in rows if json.loads(s)["step"]>start]
            if extra:write(directory/f"recovery_{filename}_{time.time_ns()}.json",extra)
            p.write_text("".join(s+"\n" for s in rows if json.loads(s)["step"]<=start))
    total=3 if smoke else 1536
    plan=read(SCHEDULE)["batches"]
    objective=ObjectiveV2()
    if not start:
        with torch.no_grad():
            maps=tuple(torch.from_numpy(np.array(x[:2],copy=True)).cuda().float() for x in banks[23][0])
            ref=frozen_readout(agg,maps[-1])
            for n,m in models.items():
                out=m(maps,agg,True)
                assert out["raw"].count_nonzero()==0
                for k in ("z_ab","z_abc"):
                    if out[k] is not None:assert (out[k]-ref).abs().max()<1e-6
    tick=time.monotonic();health=[]
    with (directory/"train.jsonl").open("a",buffering=1) as log,(directory/"schedule.jsonl").open("a",buffering=1) as sched:
        for step in range(start+1,total+1):
            block=(step-1)//256
            if regime=="balanced_online" and (schedule is None or (step-1)%256==0):
                t=time.monotonic()
                mined=plan_balanced(None if step==1 else models[driver],agg,banks[23],frozen,42,block)
                schedule=mined["batches"]
                np.savez_compressed(directory/f"mining_{block}.npz",**mined)
                print(directory.name,"refresh",block,"seconds",time.monotonic()-t,flush=True)
            if regime=="static":
                row=plan[step-1];places=row["places"];grid=row["size"]
            else:
                places=schedule[(step-1)%256];grid=20 if step%4==0 else 23
            assert len(places)==len(set(places))==16 and min(places)>=0 and max(places)<4096
            coverage.update(places)
            maps,labels,pos,neg=pack(banks,places,grid)
            with torch.no_grad():reference=frozen_readout(agg,maps[-1])
            entry=dict(step=step,grid=grid,arms={})
            for n,m in models.items():
                opt=opts[n];opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group["lr"]=group["initial_lr"]*lr_factor(step)
                # Encode eight images at a time, retaining the full 64-image
                # metric-learning graph. Checkpointing recomputes GPU forwards
                # during the single joint backward instead of retaining all
                # intermediate activations.
                from torch.utils.checkpoint import checkpoint as activation_checkpoint
                ab_parts=[];abc_parts=[];errors=[];images=[]
                def encode(*inputs, model=m):
                    output=model(inputs,agg,True)
                    with torch.no_grad():
                        b=output["base"].flatten(1).norm(dim=1)
                        d=output["delta"].flatten(1).norm(dim=1)
                        error=(d-b).abs()/b.clamp_min(1e-30)
                        image=d/inputs[-1].flatten(1).norm(dim=1)
                    return output["z_ab"],output["z_abc"],error,image
                for begin in range(0,len(labels),8):
                    ab_z,abc_z,error,image=activation_checkpoint(
                        encode,*(x[begin:begin+8] for x in maps),use_reentrant=False)
                    ab_parts.append(ab_z)
                    if abc_z is not None:abc_parts.append(abc_z)
                    errors.append(error);images.append(image)
                out=dict(z_ab=torch.cat(ab_parts),z_abc=torch.cat(abc_parts) if abc_parts else None)
                loss,metrics=objective(out,reference,labels,pos,neg)
                assert torch.isfinite(loss)
                loss.backward()
                if smoke:
                    grads={}
                    for name,p in m.named_parameters():
                        assert p.grad is not None and torch.isfinite(p.grad).all(),name
                        grads[name]=p.grad.abs().max().item()
                        if step>=2 and name.endswith("weight"):assert grads[name]>0,(n,name)
                    health.append(dict(arm=n,step=step,grads=grads))
                norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for k,v in m.state_dict().items():emas[n][k].mul_(.995).add_(v,alpha=.005)
                    err=torch.cat(errors).max().item();assert err<1e-6
                    image=torch.cat(images).mean().item()
                entry["arms"][n]=dict(loss=loss.item(),**metrics,energy_error=err,image_ratio=image,grad=norm.item())
                del out,loss
            sched.write(json.dumps(dict(step=step,grid=grid,places=places,coverage=len(coverage)))+"\n")
            log.write(json.dumps(entry)+"\n")
            if step%16==0 or smoke:print(directory.name,step,"elapsed",round(time.monotonic()-tick,1),"coverage",len(coverage),flush=True)
            if step%32==0 or step==total:
                temp=checkpoint.with_suffix(".tmp")
                torch.save(dict(step=step,models={n:m.state_dict() for n,m in models.items()},
                    optimizers={n:o.state_dict() for n,o in opts.items()},ema=emas,schedule=schedule,coverage=sorted(coverage)),temp)
                temp.replace(checkpoint);write(directory/"checkpoint_hash.json",dict(step=step,sha256=file_hash(checkpoint)))
    if smoke and health:write(directory/"gradients.json",health)
    for n,m in models.items():
        m.eval();path=directory/(n+"_final.pt")
        if not path.exists():
            torch.save(dict(step=total,online={k:v.cpu() for k,v in m.state_dict().items()},
                            ema={k:(v/(1-.995**total)).cpu() for k,v in emas[n].items()}),path)
    write(directory/"final_hashes.json",{n:file_hash(directory/(n+"_final.pt")) for n in models})
    write(directory/"complete.json",dict(step=total,coverage=len(coverage),regime=regime))
    del opts,pairs,emas
    return models


def configure():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==GPU and torch.cuda.is_available()
    print("GPU free MiB at start", torch.cuda.mem_get_info()[0]//1024**2, flush=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.mha.set_fastpath_enabled(False);torch.use_deterministic_algorithms(True)
    return load_official(".cache/boq_official_v1",str(Path.home()/".cache/torch/hub/facebookresearch_dinov2_main"),"cuda")
