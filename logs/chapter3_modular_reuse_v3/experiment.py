"""Real-image, single-stage modular reuse v3 experiment. All artifacts local."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
if __name__=="__main__":sys.modules["experiment"]=sys.modules[__name__]
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT))
import random,json,time,math
from contextlib import nullcontext
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from model import ModularReuse
from losses import margin_term
from checks import activity_check, verify_common_initialization, load_frozen
from src.models.official_boq import load_official
from scripts.train_light_abc_vpr import read,write,gps_distance,retrieve,paired
from scripts.clean_joint_v2_mining import ObjectiveV2
from src.dataloaders.train.gsv_cities import GSVCitiesDataset
from scripts.train_hcen_vpr import PlaceBatches

ARMS=("p1_a","p1_b","p1_ac","p1_abc","p2_ac_loss")


def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)


class LiveBatches(PlaceBatches):
    def __getitem__(self,index):
        values=[]
        for p in self.schedule[index]:
            state=random.getstate(),np.random.get_state(),torch.get_rng_state()
            try:
                value=int(np.random.SeedSequence([42,index,p]).generate_state(1)[0])
                random.seed(value);np.random.seed(value);torch.manual_seed(value)
                values.append(self.places.dataset[self.places.indices[p]])
            finally:
                random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
        return (torch.cat([v[0] for v in values]),torch.tensor(self.schedule[index]).repeat_interleave(4),
                torch.cat([v[2]["coordinates"] for v in values]))

def dataset_and_schedule():
    seed()
    transform=T.Compose([T.Resize((280,280),interpolation=T.InterpolationMode.BICUBIC,antialias=True),
        T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    data=GSVCitiesDataset(dataset_path=ROOT/"datasets/gsv_cities",cities="all",img_per_place=4,
        random_sample_from_each_place=True,transform=transform,return_metadata=True)
    rng=np.random.default_rng(42)
    schedule=[rng.choice(len(data),16,replace=False).tolist() for _ in range(2000)]
    path=OUT/"schedule.json"
    if path.exists():assert read(path)==schedule
    else:write(path,schedule)
    write(OUT/"dataset.json",dict(places=len(data),image_size=280,steps=2000,
        img_per_place=4,all_cities=True,place_ids=data.places_ids.tolist()))
    return data,schedule


def context(dtype):
    return torch.amp.autocast("cuda",dtype=dtype) if dtype else nullcontext()


def official_snapshot(official):
    # Direct comparison only, no additional digest scans.
    return {k:v.cpu().clone() for k,v in official.state_dict().items()}


def check_official(official,snapshot):
    assert all(not p.requires_grad and p.grad is None for p in official.parameters())
    assert all(torch.equal(snapshot[k],v.cpu()) for k,v in official.state_dict().items())


def load_adapter(arm):
    seed();return ModularReuse(arm).cuda()


def encode(model,images,official,dtype,grad=True):
    parts=[]
    for chunk in images.split(4):
        with context(dtype):
            if model is not None and model.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                z=checkpoint(lambda inputs:model(inputs,official),chunk,use_reentrant=False)
            else:
                z=model(chunk,official) if model is not None else official(chunk)
        parts.append(torch.nn.functional.normalize(z.float(),dim=1))
    return torch.cat(parts)


def metric_loss(z,ref,labels,coordinates,arm=None):
    pos=(labels[:,None]==labels[None])&~torch.eye(len(labels),device="cuda",dtype=torch.bool)
    neg=(labels[:,None]!=labels[None])&torch.from_numpy(gps_distance(coordinates)>=50.).cuda()
    objective=ObjectiveV2()
    with torch.no_grad():
        s=objective.miner.distance(z,z)
        pos_pairs=torch.where(pos&(s-objective.miner.epsilon<s.masked_fill(~neg,-torch.inf).amax(1,keepdim=True)))
        neg_pairs=torch.where(neg&(s+objective.miner.epsilon>s.masked_fill(~pos,torch.inf).amin(1,keepdim=True)))
    ms=objective.ms(z,labels,(*pos_pairs,*neg_pairs))
    anchor=(z-ref.detach()).square().sum(1).mean()
    margin=z.sum()*0.
    if arm=="p2_ac_loss":margin=margin_term(z,labels,coordinates)
    return ms+.05*anchor+.5*margin,dict(ms=ms.item(),anchor=anchor.item(),margin=margin.item())


def smoke(official,snapshot,data,schedule,dtype):
    path=OUT/"smoke.json"
    if path.exists():
        assert read(path)["passed"];return
    results={}
    for arm in ARMS:
        model=load_adapter(arm);model.eval()
        print("PARAMETERS",arm,sum(p.numel() for p in model.parameters()),flush=True)
        errors={}
        with torch.no_grad():
            for size in (280,322):
                image=torch.randn(2,3,size,size,device="cuda")
                ref=official(image);z=model(image,official)
                error=(z-ref).abs().max().item();assert error<1e-5,(arm,size,error)
                errors[str(size)]=error
        model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.001)
        loader=LiveBatches(data,list(range(len(data))),schedule[:3])
        health=[]
        for step in range(3):
            images,labels,gps=loader[step];images=images.cuda();labels=labels.cuda()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():ref=encode(None,images,official,dtype)
            z=encode(model,images,official,dtype)
            loss,stats=metric_loss(z,ref,labels,gps.numpy(),arm)
            assert torch.isfinite(loss);loss.backward()
            gradients={}
            for n,p in model.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(),(arm,step,n)
                gradients[n]=float(p.grad.abs().max())
            if step==1:
                for n,p in model.named_parameters():
                    if n.endswith("weight"):assert gradients[n]>0,(arm,n)
            assert all(p.grad is None for p in official.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            health.append(dict(step=step+1,loss=loss.item(),grads=gradients))
        results[arm]=dict(identity_errors=errors,health=health,parameters=sum(p.numel() for p in model.parameters()))
        print("SMOKE",arm,"passed",flush=True)
        del model,opt,z,loss
        torch.cuda.empty_cache()
    check_official(official,snapshot)
    write(path,dict(passed=True,results=results))


def train(arm,official,data,schedule,dtype):
    directory=OUT/arm;directory.mkdir(exist_ok=True)
    model=load_adapter(arm)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.001)
    scaler=torch.amp.GradScaler("cuda",enabled=dtype==torch.float16)
    start=0
    path=directory/"training.pt"
    if path.exists():
        state=torch.load(path,map_location="cuda",weights_only=False)
        model.load_state_dict(state["weights"]);opt.load_state_dict(state["optimizer"]);start=state["step"]
        scaler.load_state_dict(state["scaler"])
    def save(step):
        temp=path.with_suffix(".tmp")
        torch.save(dict(step=step,weights=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict()),temp)
        temp.replace(path)
    log=directory/"train.jsonl"
    if log.exists():
        rows=log.read_text().splitlines();extra=[r for r in rows if json.loads(r)["step"]>start]
        if extra:write(directory/f"uncheckpointed_{time.time_ns()}.json",extra)
        log.write_text("".join(r+"\n" for r in rows if json.loads(r)["step"]<=start))
    # LiveBatches index retains the absolute step for matched view selection.
    full=LiveBatches(data,list(range(len(data))),schedule)
    indices=list(range(start,2000))
    loader=DataLoader(torch.utils.data.Subset(full,indices),batch_size=None,num_workers=4,pin_memory=True)
    model.train();tick=time.monotonic()
    with log.open("a",buffering=1) as stream:
        for step,batch in enumerate(loader,start+1):
            images,labels,gps=batch;images=images.cuda(non_blocking=True);labels=labels.cuda()
            factor=step/100 if step<=100 else .5*(1+math.cos(math.pi*(step-100)/1900))
            for g in opt.param_groups:g["lr"]=2e-4*factor
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():ref=encode(None,images,official,dtype)
            z=encode(model,images,official,dtype)
            loss,stats=metric_loss(z,ref,labels,gps.numpy(),arm)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scaler.step(opt);scaler.update()
            if step==200:
                activity_check(model,arm,images,official,directory)
            row=dict(step=step,loss=loss.item(),**stats,grad=grad.item(),elapsed=time.monotonic()-tick,
                     lr=opt.param_groups[0]["lr"],peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            stream.write(json.dumps(row)+"\n")
            if step%10==0:print(arm,row,flush=True)
            if step%50==0 or step==2000:save(step)
    model.eval()
    if not (directory/"final.pt").exists():
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},directory/"final.pt")
    write(directory/"complete.json",dict(steps=2000,parameters=sum(p.numel() for p in model.parameters())))
    del opt,full,loader
    return model


@torch.no_grad()
def latency(model,official):
    x=torch.randn(1,3,322,322,device="cuda")
    forward=lambda:official(x) if model is None else model(x,official)
    for _ in range(10):forward()
    timings=[]
    for _ in range(50):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();forward();b.record();torch.cuda.synchronize()
        timings.append(a.elapsed_time(b))
    return dict(ms_mean=float(np.mean(timings)),ms_median=float(np.median(timings)),precision="fp32",batch=1,repeats=50)


@torch.no_grad()
def evaluate(model,name,official):
    from src.dataloaders.valid.pittsburgh import PittsburghDataset
    from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
    transform=T.Compose([T.ToTensor(),T.Resize((322,322),interpolation=T.InterpolationMode.BICUBIC,antialias=True),
                        T.Normalize((.485,.456,.406),(.229,.224,.225))])
    if model is not None:model.eval()
    latency_path=OUT/name/"latency.json";latency_path.parent.mkdir(exist_ok=True)
    if not latency_path.exists():write(latency_path,latency(model,official))
    for ds,folder,expected in (("pitts-val","pitts30k-val",7608),("pitts-test","pitts30k-test",6816),("msls-val","msls-val",740)):
        target=OUT/name/(ds+"_322.json")
        if target.exists():continue
        dataset=(MapillarySLSDataset if ds=="msls-val" else PittsburghDataset)(ROOT/"datasets"/folder,transform)
        assert dataset.num_queries==expected
        descriptors=np.empty((len(dataset),12288),np.float32)
        for i,(images,ids) in enumerate(DataLoader(dataset,batch_size=8,num_workers=4,pin_memory=True)):
            z=encode(model,images.cuda(non_blocking=True),official,None)
            descriptors[ids.numpy()]=z.cpu().numpy()
            if i%200==0:print("EVAL",name,ds,i*8,len(dataset),flush=True)
        q=np.arange(dataset.num_references,len(dataset));gallery=np.arange(dataset.num_references)
        top,hits=retrieve(descriptors,q,gallery,dataset.ground_truth)
        np.savez_compressed(target.with_suffix(".npz"),query_ids=q,top20=top,hits=hits)
        write(target,dict(queries=len(q),counts=hits.sum(0).tolist(),recall=(hits.mean(0)*100).tolist()))
        print("EVAL COMPLETE",name,ds,flush=True)


def report():
    lines=["# Modular reuse v3","","| Model | Params(M) | Latency fp32 ms | Pitts-val R@1 | Pitts-test R@1 | MSLS-val R@1 | ΔBoQ总命中 |",
           "|---|---:|---:|---|---|---|---:|"]
    for arm in ("baseline",*ARMS):
        params=0 if arm=="baseline" else read(OUT/arm/"complete.json")["parameters"] if (OUT/arm/"complete.json").exists() else None
        if not (OUT/arm/"latency.json").exists():continue
        cells=[];net=0;full=True
        previous_arm="baseline"
    for arm in ARMS:
        for ds in ("pitts-val","pitts-test","msls-val"):
            p=OUT/arm/(ds+"_322.npz")
            if not p.exists():continue
            with np.load(p) as z:current=z["hits"][:,0]
            for reference in dict.fromkeys(("baseline",previous_arm)+(("p1_ac",) if arm=="p2_ac_loss" else ())):
                with np.load(OUT/reference/(ds+"_322.npz")) as z:old=z["hits"][:,0]
                r=paired(old,current)
                lines.append(f"\n{ds} {reference}→{arm}，修复{r['win']}，误伤{r['loss']}，净增{r['net']}，p={r['p_two_sided']:.6g}。")
        previous_arm=arm
    lines += ["","P1四臂使用L_MS+.05anchor，P2 AC使用同初值、同批次并增加.5margin。MS负例过滤50m，margin负例过滤25m。所有模块半径.025，无骨干适配器。",
              "Anchor主路仅L12，ConditionalComplement保留三层输入。官方proj_c为3x3，保持冻结，在其输出后加EMA-Res。",
              "第200步活跃度仅记录。延迟为共享GPU实测，受其他任务影响。所有臂seed42、2000步、实时280训练、仅322评测。所有文件及权重哈希均跳过。"]
    (OUT/"final_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    import fcntl
    lock=open("/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seed();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.benchmark=False
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    write(OUT/"contract.json",dict(arms=list(ARMS),seed=42,steps=2000,warmup=100,lr=2e-4,wd=.001,clip=1.,
        train_size=280,test_size=322,live_images=True,cache=False,lambda_anchor=.05,
        independent_QCM=2,rho=.025,no_SMA=True,margin_weight=.5,margin=.10,MS_GPS=50,margin_GPS=25,precision=str(dtype),CCF_norm_policy="anchor last only;parallel conditional L8/L10/L12;raw official features",
        microbatch=4,full_batch=64,hash_policy="all file/tensor hashes skipped; direct official state comparison"))
    def status(phase,arm=None):
        write(OUT/"status.json",dict(phase=phase,arm=arm))
    try:
        official=load_frozen()
        snapshot=official_snapshot(official)
        verify_common_initialization(official)
        data,schedule=dataset_and_schedule()
        status("smoke");smoke(official,snapshot,data,schedule,dtype)
        status("baseline_evaluation");evaluate(None,"baseline",official);report()
        for arm in ARMS:
            status("training",arm);model=train(arm,official,data,schedule,dtype)
            check_official(official,snapshot)
            status("evaluation",arm);evaluate(model,arm,official)
            check_official(official,snapshot);report()
            del model;torch.cuda.empty_cache()
        status("complete");report()
        write(OUT/"scope_completion.json",dict(completed=list(ARMS),skipped=[]))
    except Exception as e:
        import traceback
        write(OUT/"failure.json",dict(error=str(e),traceback=traceback.format_exc()))
        status("failed");raise





if __name__=="__main__":main()
