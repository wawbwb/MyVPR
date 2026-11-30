"""Resolution, seed, allocation, and query-rank audit with frozen training schedules."""
import argparse
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
import shutil
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_joint_deep as deep
from scripts import chapter3_joint_warmup as warm
from scripts.chapter3_c_mid_test_transfer import PittsburghDataset,replication

o,v6,v3,p=deep.online,deep.v6,deep.v3,deep.p
OUT=Path("logs/chapter3_joint_v12_resolution")
ORIGINAL=deep.OUT

def make_model():
    s=p.public.s
    model=s.intervention.complement.make_adapter(s.rules.author(s.rules.settings(True)),.025)
    model.eval().requires_grad_(False)
    model.fusion_layers=(8,10,12)
    return model

def make_arm(model,seed=42,uniform=False):
    o.SEED=seed
    arm,opt,guard=deep.build(model,v6.read(v3.OUT/"recipe.json")["tau"])
    if uniform:
        # Preserve the parameter set and optimizer. Zero regional logits give unit weights.
        with torch.no_grad():
            for param in arm.b.scorer.parameters():
                param.zero_()
        arm.b.scorer.requires_grad_(False)
    return arm,opt,guard

@torch.inference_mode()
def rank_report(values,q,g,truth):
    result={}
    for name,array in values.items():
        top,rank,margins,top_scores=[],[],[],[]
        for start in range(0,len(q),32):
            queries=torch.from_numpy(array[q[start:start+32]]).cuda()
            best=torch.stack([(queries[i]*torch.from_numpy(array[g[np.asarray(gt,dtype=int)]]).cuda()).sum(1).max()
                              for i,gt in enumerate(truth[start:start+len(queries)])])
            count=torch.zeros(len(queries),device="cuda",dtype=torch.long)
            sv=queries.new_full((len(queries),10),-torch.inf)
            si=torch.zeros((len(queries),10),device="cuda",dtype=torch.long)
            rival=queries.new_full((len(queries),),-torch.inf)
            for offset in range(0,len(g),512):
                scores=queries@torch.from_numpy(array[g[offset:offset+512]]).cuda().T
                vals,ids=scores.topk(10)
                sv,picks=torch.cat((sv,vals),1).topk(10)
                si=torch.cat((si,ids+offset),1).gather(1,picks)
                for i,gt in enumerate(truth[start:start+len(queries)]):
                    local=np.asarray(gt,dtype=int)-offset
                    local=local[(local>=0)&(local<scores.shape[1])]
                    scores[i,torch.as_tensor(local,device="cuda")]=-torch.inf
                count+=(scores>best[:,None]).sum(1)
                rival=torch.maximum(rival,scores.amax(1))
            rank.extend((count+1).cpu().tolist())
            margins.extend((best-rival).cpu().tolist())
            top.extend(si.cpu().tolist())
            top_scores.extend(sv.cpu().tolist())
        result[name]=dict(rank=np.array(rank),top=np.array(top),margin=np.array(margins),
                          top_scores=np.array(top_scores))
    return result

@torch.inference_mode()
def evaluate(model,arms,label,staged=False):
    dest=OUT/label
    dest.mkdir(parents=True,exist_ok=True)
    stage_model=predictor=heads=None
    if staged:
        s=p.public.s
        stage_model=s.intervention.build(s.rules.settings(True),torch.device("cuda")).eval()
        predictor=p.public.region.predictor.load_head().cuda().eval()
        state=torch.load("logs/chapter3_abc_locked_322_v1/model/c_continued.pt",
                         weights_only=True,map_location="cpu")
        agg=stage_model.visual.aggregator
        heads={}
        for seed in (42,43,44):
            h=p.public.c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
            h.load_state_dict(state[f"clean_{seed}"])
            heads[f"staged_{seed}"]=h
    for size in (280,322):
        path=dest/f"pitts-test_{size}.json"
        if path.exists():
            continue
        ds=PittsburghDataset(Path("datasets/pitts30k-test"),replication.old.res.input_transform(size))
        q=np.arange(ds.num_references,len(ds))
        g=np.arange(ds.num_references)
        values={k:np.empty((len(ds),12288),np.float32) for k in ("boq",*arms)}
        if staged:
            values.update({k:np.empty_like(values["boq"]) for k in heads})
        cached=all((dest/f"descriptors_{size}_{name}.npy").exists() for name in values)
        if cached:
            values={name:np.load(dest/f"descriptors_{size}_{name}.npy",mmap_mode="r") for name in values}
        for step,(images,ids) in enumerate(DataLoader(ds,batch_size=2,num_workers=4),1):
            if cached:
                break
            layers=p.public.region.selected_features(model,images.cuda())
            values["boq"][ids.numpy()]=model.readout(layers[-1]).cpu().numpy()
            for name,arm in arms.items():
                values[name][ids.numpy()]=deep.first.readout(model,arm,layers)[0].cpu().numpy()
            if staged:
                feat=p.public.c.prior.extract(stage_model,predictor,images,ids.tolist())
                z=p.public.read_many(stage_model.visual.aggregator,feat,heads)
                for name,value in z.items():
                    values[name][ids.numpy()]=value.cpu().numpy()
            if step==1 or step%1000==0:
                print(label,size,"encoded",int(ids[-1])+1,"/",len(ds),flush=True)
        for name,value in values.items():
            if not cached:
                np.save(dest/f"descriptors_{size}_{name}.npy",value)
        torch.cuda.empty_cache()
        rankings=rank_report(values,q,g,ds.ground_truth)
        np.savez_compressed(dest/f"pitts-test_{size}_ranks.npz",
                            **{f"{k}_{field}":v for k,r in rankings.items() for field,v in r.items()})
        def paired(a,b):
            ra,rb=rankings[a]["rank"],rankings[b]["rank"]
            gained=int(((ra>1)&(rb==1)).sum())
            lost=int(((ra==1)&(rb>1)).sum())
            from scipy.stats import binomtest
            return dict(gained=gained,lost=lost,net=gained-lost,
                        mcnemar_exact_p=float(binomtest(gained,gained+lost,.5).pvalue) if gained+lost else 1.)
        report=dict(size=size,queries=len(q),results={k:dict(correct=[int((r["rank"]<=i).sum()) for i in (1,10)])
                                                     for k,r in rankings.items()},
                    vs_boq={k:paired("boq",k) for k in rankings if k!="boq"})
        if "joint_42" in rankings and "radial_42" in rankings:
            a,b=rankings["joint_42"],rankings["radial_42"]
            mask=((a["rank"]<=1)!=(b["rank"]<=1))|((a["rank"]<=10)!=(b["rank"]<=10))
            cases=[]
            for i in np.flatnonzero(mask):
                cases.append(dict(query=int(i),query_path=str(ds.qImages[i]),
                                  joint_rank=int(a["rank"][i]),radial_rank=int(b["rank"][i]),
                                  joint_top=[str(ds.dbImages[x]) for x in a["top"][i,:3]],
                                  radial_top=[str(ds.dbImages[x]) for x in b["top"][i,:3]],
                                  joint_margin=float(a["margin"][i]),radial_margin=float(b["margin"][i]),
                                  top_distractor_changed=bool(a["top"][i,0]!=b["top"][i,0])))
            v6.write(dest/f"flips_{size}.json",cases)
            report["radial_vs_joint"]=paired("joint_42","radial_42")
        for j in rankings:
            if j.startswith("joint"):
                for s in rankings:
                    if s.startswith("staged"):
                        report.setdefault("vs_staged",{})[j+"_vs_"+s]=paired(s,j)
        if label=="audit" and size==322 and "joint_42" in rankings:
            assert report["results"]["joint_42"]["correct"]==[6389,6670]
            assert report["results"]["radial_42"]["correct"]==[6387,6673]
        v6.write(path,report)
        print(label,size,report,flush=True)

def train(seed,uniform):
    label=f"seed{seed}_"+("uniform" if uniform else "spatial")
    dest=OUT/label
    dest.mkdir(parents=True,exist_ok=True)
    for file in ORIGINAL.glob("gallery_*.json"):
        target=dest/file.name
        if not target.exists():
            shutil.copyfile(file,target)
    model=make_model()
    arm,opt,guard=make_arm(model,seed,uniform)
    # Fixed saved batches isolate allocation and initialization from online mining changes.
    o.OUT=dest
    deep.v7.update=deep.update
    o.RATES=(5e-4,8e-4,7e-4)
    v6.write(dest/"configuration.json",dict(seed=seed,uniform=uniform,
               batches_from=str(ORIGINAL),steps=o.STEPS,code=v6.code_hash(Path(__file__))))
    src=v3.OUT/"bank"
    bank=(tuple(np.load(src/f"l{k}.npy",mmap_mode="r") for k in (8,10,12)),
          np.load(src/"boq.npy"),np.load(src/"gps.npy"))
    o.train(model,(arm,opt,guard),bank,v6.read(o.long.OUT/"schedule.json")["batches"])
    del bank,opt
    evaluate(model,{f"joint_{seed}":arm.eval()},label)
    del model,arm
    torch.cuda.empty_cache()

def main():
    os.chdir(ROOT)
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==p.public.s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2200*1024**2
    torch.cuda.set_per_process_memory_fraction(.085)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    OUT.mkdir(exist_ok=True)
    model=make_model()
    joint,_,_=make_arm(model)
    state=torch.load(ORIGINAL/"training.pt",weights_only=True,map_location="cpu")
    joint.load_state_dict(state["weights"])
    del state
    other=make_model()
    radial,*_=warm.build(other,v6.read(v3.OUT/"recipe.json")["tau"],False)
    state=torch.load(warm.OUT/"radial/training.pt",weights_only=True,map_location="cpu")
    radial.load_state_dict(state["weights"])
    radial.b.set_rho(.025)
    del state,other
    evaluate(model,{"joint_42":joint.eval(),"radial_42":radial.eval()},"audit",True)
    del model,joint,radial
    torch.cuda.empty_cache()
    for seed,uniform in ((43,False),(44,False),(42,True)):
        train(seed,uniform)

if __name__=="__main__":
    main()
