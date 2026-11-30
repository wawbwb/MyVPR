"""Single-run CRG/RBRA/DRA with GSV-only mining and fixed final evaluation."""
from copy import deepcopy
import argparse
import fcntl
import math
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_joint_structure as legacy
from scripts.chapter3_c_mid_test_transfer import PittsburghDataset, replication

p,v3,first=legacy.p,legacy.v3,legacy.first
OUT=Path("logs/chapter3_joint_unified_v1")
CONFIG=dict(train_places=4096,monitor_places=128,steps=1024,batch_places=12,
            refresh=256,active_places=1024,patch_cap=.035,budget=.022,
            b_local=.02,anchor=.10,keep=.03,ema=.995,seed=42113)
ARMS={"a42":("a",42),"ab42":("ab",42),"abc42":("abc",42),
      "abc43":("abc",43),"abc44":("abc",44)}
RATES=(2e-4,2e-5,2.5e-4)


def open_contract(directory,value):
    path=directory/"contract.json"
    if path.exists():
        if legacy.read(path)!=value:
            raise ValueError("Immutable unified experiment contract mismatch")
        return
    if (directory/"training.pt").exists() or (directory/"progress.json").exists():
        raise ValueError("Existing state requires its original contract")
    directory.mkdir(parents=True,exist_ok=True)
    legacy.write(path,value)


def center(x):
    h,w=x.shape[-2:]
    hh,ww=h//4*4,w//4*4
    y,z=(h-hh)//2,(w-ww)//2
    return x[...,y:y+hh,z:z+ww],(z,w-z-ww,y,h-y-hh)


def region_maps(x):
    cropped,_=center(x)
    tiles=F.adaptive_avg_pool2d(cropped,4).flatten(2).transpose(1,2)
    return F.normalize(tiles-tiles.mean(1,keepdim=True),dim=-1)


def expand_regions(x,size,fill):
    h,w=size
    hh,ww=h//4*4,w//4*4
    y,z=(h-hh)//2,(w-ww)//2
    field=F.interpolate(x,size=(hh,ww),mode="bilinear",align_corners=False)
    return F.pad(field,(z,w-z-ww,y,h-y-hh),value=fill)


class CRG(legacy.DepthGatedResidual):
    def __init__(self,source):
        super().__init__(source)
        for layer in self.modules():
            if isinstance(layer,(nn.Linear,nn.Conv2d,nn.LayerNorm)):
                layer.reset_parameters()
        nn.init.normal_(self.depth_gate[-1].weight,std=.005)
        nn.init.zeros_(self.depth_gate[-1].bias)
        for head in (self.up,*(branch.up for branch in self.complement.branches)):
            nn.init.zeros_(head.weight)


class RBRA(nn.Module):
    def __init__(self,adaptive):
        super().__init__()
        self.scorer=nn.Sequential(nn.Linear(768,32),nn.GELU(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.scorer[-1].weight)
        self.scorer.requires_grad_(adaptive)
        self.adaptive=adaptive

    def scores(self,last):
        return self.scorer(region_maps(last)).squeeze(-1)

    def forward(self,last,raw):
        norm=last.norm(dim=1,keepdim=True)
        proposal=.2*(768**-.5)*norm*raw
        scores=self.scores(last)
        centered=scores-scores.mean(1,keepdim=True)
        weights=1.+.25*centered.tanh()
        weight_map=expand_regions(weights.unflatten(1,(4,4))[:,None],last.shape[-2:],1.)
        candidate=proposal*weight_map
        # The epsilon gives a unit derivative at the exact zero start.
        ratio=((proposal.square().sum((1,2,3))+1e-8)/
               (candidate.square().sum((1,2,3))+1e-8)).sqrt()
        candidate=candidate*ratio[:,None,None,None]
        local_limit=(CONFIG["patch_cap"]*norm).clamp_min(1e-12)
        local=candidate*torch.rsqrt(1.+(candidate.norm(dim=1,keepdim=True)/local_limit).square())
        image_limit=CONFIG["budget"]*last.flatten(1).norm(dim=1).clamp_min(1e-12)
        scale=torch.rsqrt(1.+(local.flatten(1).norm(dim=1)/image_limit).square())
        return local*scale[:,None,None,None]


class DRA(p.public.c.SharedRouter):
    def regions(self,feature):
        crop,_=center(feature)
        return super().regions(crop)

    def bias(self,regions,query,block,size):
        q=F.normalize(self.query[block](query),dim=-1).mean(1,keepdim=True)
        k=F.normalize(self.key[block](regions),dim=-1)
        mask=.75*self.scale[block].tanh()*(q@k.transpose(1,2))
        mask=expand_regions(mask.unflatten(2,(4,4)),size,0.).flatten(2)
        return mask.expand(-1,query.shape[1],-1)


def make_model():
    settings=p.public.s
    args=settings.rules.settings(True)
    model=settings.intervention.complement.make_adapter(settings.rules.author(args),.025)
    model.eval().requires_grad_(False)
    model.fusion_layers=(8,10,12)
    return model


def make_arm(model,kind,seed):
    torch.manual_seed(seed)
    a=CRG(deepcopy(model.neck))
    b=RBRA(kind!="a")
    agg=model.visual.aggregator
    c=DRA(agg.proj_c.in_channels,agg.boqs) if kind=="abc" else None
    arm=legacy.JointAdapter(a,b,c,cross_layer=True).cuda()
    arm.a.requires_grad_(True)
    groups=[]
    for part,rate in zip((arm.a,arm.b,arm.c),RATES):
        if part is not None:
            params=[x for x in part.parameters() if x.requires_grad]
            if params:groups.append(dict(params=params,lr=rate,initial_lr=rate))
    return arm,torch.optim.AdamW(groups,weight_decay=.001)


def cache(model):
    settings=p.public.s
    cfg=settings.rules.settings(True)
    data,index,source=settings.rules.context(cfg)
    candidates=np.arange(len(index["train_indices"]))
    chosen=np.random.default_rng(CONFIG["seed"]).choice(candidates,
                    CONFIG["train_places"]+CONFIG["monitor_places"],replace=False).tolist()
    directory=OUT/"gsv"
    directory.mkdir(exist_ok=True)
    contract=dict(places=chosen,train_count=CONFIG["train_places"],monitor_count=CONFIG["monitor_places"],
                  official_hash=legacy.tensor_hash(model.visual))
    open_contract(directory,contract)
    rows=4*len(chosen)
    maps=[]
    for layer in (8,10,12):
        path=directory/f"l{layer}.npy"
        mode="r+" if path.exists() else "w+"
        maps.append(np.lib.format.open_memmap(path,mode=mode,dtype=np.float16,shape=(rows,768,20,20)))
    def mapped(name,shape,dtype=np.float32):
        path=directory/name
        return np.lib.format.open_memmap(path,mode="r+" if path.exists() else "w+",
                                        dtype=dtype,shape=shape)
    desc=mapped("boq.npy",(rows,12288))
    gps=mapped("gps.npy",(rows,2),np.float64)
    progress=directory/"progress.json"
    cursor=legacy.read(progress)["cursor"] if progress.exists() else 0
    assert cursor%32==0 or cursor==rows
    if cursor<rows:
        plan=[chosen[i:i+8] for i in range(cursor//4,len(chosen),8)]
        loader=DataLoader(v3.PlaceBatches(data,index["train_indices"],plan),batch_size=None,num_workers=4)
        for step,(images,ids,xy) in enumerate(loader,1):
            gps[cursor:cursor+len(images)]=xy.numpy()
            for pixels in images.split(2):
                layers=p.public.region.selected_features(model,pixels.cuda())
                for target,value in zip(maps,layers):
                    target[cursor:cursor+len(pixels)]=value.cpu().half().numpy()
                desc[cursor:cursor+len(pixels)]=model.readout(layers[-1]).cpu().numpy()
                cursor+=len(pixels)
            if step%16==0 or cursor==rows:
                for target in (*maps,desc,gps):target.flush()
                legacy.write(progress,dict(cursor=cursor,total=rows))
                print("cache",cursor,"/",rows,flush=True)
    return tuple(maps),desc,gps


def packed(bank,places,size,shift):
    features,_,coords=bank
    ids=(np.array(places)[:,None]*4+np.arange(4)).ravel()
    labels=torch.as_tensor(np.repeat(places,4),device="cuda")
    chunks=[]
    for start in range(0,len(ids),2):
        local=[]
        for array in features:
            x=torch.from_numpy(array[ids[start:start+2]].copy()).cuda().float()
            if size!=20:
                x=F.interpolate(x,size=(size,size),mode="bilinear",align_corners=False)
            if shift:
                theta=x.new_tensor([[1.,0.,shift],[0.,1.,-shift]])[None].expand(len(x),-1,-1)
                grid=F.affine_grid(theta,x.shape,align_corners=False)
                x=F.grid_sample(x,grid,mode="bilinear",padding_mode="border",align_corners=False)
            local.append(x.cpu())
        chunks.append(tuple(local))
    return chunks,coords[ids],labels,ids


def masks(labels,coords):
    return legacy.prior.hard.masks(labels,coords)


def margin(z,positive,negative):
    scores=z@z.T
    return scores.masked_fill(~positive,-2.).amax(1)-scores.masked_fill(~negative,-2.).amax(1)


def ab_loss(z,base,labels,coords,loss_fn):
    pos,neg=masks(labels,coords)
    scores=z@z.T
    valid=neg.any(1)
    worst=scores.masked_fill(~pos,2.).amin(1)
    rival=scores.masked_fill(~neg,-2.).amax(1)
    rank=(F.softplus((rival-worst)/.04)*valid).sum()/valid.sum().clamp_min(1)
    old=margin(base,pos,neg)
    now=margin(z,pos,neg)
    keep=(F.relu(old.clamp(max=.03)-now)*(old>0)).mean()
    anchored=(z-base).square().sum(1).mean()
    return first.gps_filtered_retrieval(loss_fn,z,labels,coords)+.20*rank+keep+.10*anchored


def c_loss(z,ab,base,labels,coords,targets):
    if targets:
        query=torch.tensor([x["q"] for x in targets],device="cuda")
        positives=torch.tensor([x["p"] for x in targets],device="cuda")
        negatives=torch.tensor([x["n"] for x in targets],device="cuda")
        def terms(v):
            ps=(v[query,None]*v[positives]).sum(-1).amax(1)
            ns=(v[query,None]*v[negatives]).sum(-1).amax(1)
            return ps-ns,ns
        old,old_neg=terms(base)
        enhanced,enhanced_neg=terms(ab)
        now,now_neg=terms(z)
        flipped=torch.tensor([x["flipped"] for x in targets],device="cuda")
    else:
        pos,neg=masks(labels,coords)
        def terms(v):
            sim=v@v.T
            ns=sim.masked_fill(~neg,-2.).amax(1)
            return sim.masked_fill(~pos,-2.).amax(1)-ns,ns
        old,old_neg=terms(base)
        enhanced,enhanced_neg=terms(ab)
        now,now_neg=terms(z)
        flipped=torch.zeros_like(old,dtype=torch.bool)
    difficult=enhanced<=.06
    fix=(F.softplus((.01-now)/.025)*difficult).sum()/difficult.sum().clamp_min(1)
    safe=(old>0)|(enhanced>0)
    newly=(old<=0)&(enhanced>0)
    weight=1.+2.*(newly|flipped).float()
    target=torch.maximum(old,enhanced).clamp(max=.03)
    keep=(F.relu(target-now)*safe*weight).sum()/(safe*weight).sum().clamp_min(1)
    inflate=(F.relu(now_neg-enhanced_neg-.001)*safe*weight).sum()/(safe*weight).sum().clamp_min(1)
    stay=(z-ab).square().sum(1).mean()
    return fix+35.*keep+20.*inflate+2.*stay,dict(queries=len(now),wrong=int((enhanced<=0).sum()),
                                               rescued=int(newly.sum()),flipped=int(flipped.sum()))


@torch.no_grad()
def local_targets(features,base,labels,coords):
    grids=torch.cat([region_maps(x[-1].cuda().float()) for x in features])
    pos,neg=masks(labels,coords)
    sim=base@base.T
    pi=sim.masked_fill(~pos,-2.).argmax(1)
    ni=sim.masked_fill(~neg,-2.).argmax(1)
    positive=(grids@grids[pi].transpose(1,2)).amax(2)
    negative=(grids@grids[ni].transpose(1,2)).amax(2)
    score=positive-negative
    score=score-score.mean(1,keepdim=True)
    score=score/score.std(1,keepdim=True,unbiased=False).clamp_min(.02)
    return score.clamp(-3.,3.).softmax(1)


def update(model,trial,batch,targets,step,loss_fn,kind):
    arm,opt=trial
    features,coords,labels,ids=batch
    ab_parts,c_parts,base_parts=[],[],[]
    with torch.no_grad():
        for chunk in features:
            layers=tuple(x.cuda().float() for x in chunk)
            enhanced,_=arm.features(layers)
            ab_parts.append(model.readout(enhanced))
            base_parts.append(model.readout(layers[-1]))
            if arm.c is not None:
                c_parts.append(p.public.c.read(model.visual.aggregator,enhanced,arm.c))
    ab=torch.cat(ab_parts).requires_grad_(True)
    base=torch.cat(base_parts)
    common=ab_loss(ab,base,labels,coords,loss_fn)
    dz,=torch.autograd.grad(common,ab)
    dc=None
    extra=None
    events=None
    c_factor=.1+.9*.5*(1.-math.cos(math.pi*min(1.,step/(.25*CONFIG["steps"]))))
    if arm.c is not None:
        final=torch.cat(c_parts).requires_grad_(True)
        extra,events=c_loss(final,ab.detach(),base,labels,coords,targets)
        dc,=torch.autograd.grad(c_factor*extra,final)
    target=local_targets(features,base,labels,coords) if kind!="a" else None
    opt.zero_grad(set_to_none=True)
    grad_bounds=torch.zeros(2,device="cuda")
    b_sum=0.
    for i,(chunk,grad) in enumerate(zip(features,dz.split(2))):
        layers=tuple(x.cuda().float() for x in chunk)
        enhanced,delta=arm.features(layers)
        z=model.readout(enhanced)
        if step==1 and i==0:
            torch.testing.assert_close(z,ab[:len(z)],rtol=2e-4,atol=2e-6)
        z.backward(grad)
        if target is not None:
            scores=arm.b.scores(layers[-1])
            loss=F.kl_div(F.log_softmax(scores,dim=1),target[2*i:2*i+len(z)],reduction="batchmean")
            (CONFIG["b_local"]*loss*len(z)/len(labels)).backward()
            b_sum+=float(loss.detach())*len(z)/len(labels)
        if dc is not None:
            # C's entire gradient ends at this detached feature interface.
            zc=p.public.c.read(model.visual.aggregator,enhanced.detach(),arm.c)
            zc.backward(dc[2*i:2*i+len(zc)])
        with torch.no_grad():
            last=layers[-1]
            bounds=torch.stack(((delta.norm(dim=1)/last.norm(dim=1).clamp_min(1e-12)).max(),
                               (delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).max()))
            grad_bounds=torch.maximum(grad_bounds,bounds)
    check={}
    parts={"a_up":arm.a.up,"a_conv":arm.a.stages,"b_head":arm.b.scorer}
    if arm.c is not None:
        parts.update(c_scale=arm.c,c_project=arm.c.project)
    for name,part in parts.items():
        check[name]=sum(float(x.grad.square().sum()) for x in part.parameters()
                        if x.grad is not None)**.5
    if step==1:
        assert check["a_up"]>0
        if arm.c is not None:assert arm.c.scale.grad is not None and bool(arm.c.scale.grad.ne(0).any())
    if step==2:
        assert check["a_conv"]>0
        if kind!="a":assert check["b_head"]>0
        if arm.c is not None:assert check["c_project"]>0
    norms=[float(nn.utils.clip_grad_norm_(g["params"],1.,error_if_nonfinite=True)) for g in opt.param_groups]
    assert float(grad_bounds[0])<=CONFIG["patch_cap"]+1e-6
    assert float(grad_bounds[1])<=CONFIG["budget"]+1e-6
    opt.step()
    return dict(ab_loss=float(common.detach()),b_local=b_sum,c_loss=float(extra.detach()) if extra is not None else None,
                events=events,gradients=norms,parts=check,bounds=grad_bounds.tolist(),c_weight=c_factor)


@torch.inference_mode()
def zero_check(model,arm,bank):
    start=4*CONFIG["train_places"]
    errors=[]
    for size in (20,23):
        layers=tuple(torch.from_numpy(x[start:start+2].copy()).cuda().float() for x in bank[0])
        layers=tuple(F.interpolate(x,size=(size,size),mode="bilinear",align_corners=False) for x in layers)
        original=model.readout(layers[-1])
        feature,delta=arm.features(layers)
        z=model.readout(feature)
        assert not bool(delta.any())
        error=float((z-original).abs().max())
        if arm.c is not None:
            final=p.public.c.read(model.visual.aggregator,feature,arm.c)
            error=max(error,float((final-original).abs().max()))
        assert error<1e-6,error
        errors.append(dict(grid=size,error=error))
    return errors


@torch.inference_mode()
def encode_pool(model,arm,bank,places):
    ids=(np.array(places)[:,None]*4+np.arange(4)).ravel()
    results=[[],[]]
    for start in range(0,len(ids),2):
        layers=tuple(torch.from_numpy(x[ids[start:start+2]].copy()).cuda().float() for x in bank[0])
        feature,_=arm.features(layers)
        ab=model.readout(feature)
        abc=p.public.c.read(model.visual.aggregator,feature,arm.c) if arm.c is not None else ab
        results[0].append(ab.cpu().numpy())
        results[1].append(abc.cpu().numpy())
    return ids,np.concatenate(results[0]),np.concatenate(results[1])


@torch.inference_mode()
def mining(model,arm,bank,begin,previous):
    rng=np.random.default_rng(CONFIG["seed"]+begin)
    places=rng.choice(CONFIG["train_places"],CONFIG["active_places"],replace=False)
    ids,ab,abc=encode_pool(model,arm,bank,places)
    base=bank[1][ids]
    coords=bank[2][ids]
    events=[]
    library=torch.from_numpy(abc).cuda()
    for start in range(0,len(ids),48):
        query=torch.from_numpy(abc[start:start+48]).cuda()
        similarity=query@library.T
        valid=first.distance_metres(coords[start:start+len(query)],coords)>=50.
        valid&=ids[start:start+len(query),None]//4!=ids[None,:]//4
        score,neg=similarity.masked_fill(~torch.from_numpy(valid).cuda(),-torch.inf).topk(4,dim=1)
        for i,ns in enumerate(neg.cpu().numpy()):
            row=start+i
            source=int(ids[row])
            positive=np.flatnonzero(ids//4==source//4)
            positive=positive[positive!=row][:2]
            negatives=ns[:3]
            def gap(z):
                return float((z[row]*z[positive]).sum(1).max()-(z[row]*z[negatives]).sum(1).max())
            old,enhanced,current=gap(base),gap(ab),gap(abc)
            flipped=previous.get(str(source),current)>0 and current<=0
            previous[str(source)]=current
            events.append(dict(q=source,p=ids[positive].tolist(),n=ids[negatives].tolist(),
                               ab=enhanced,boq=old,abc=current,flipped=flipped))
    rng=np.random.default_rng(CONFIG["seed"]+begin+99)
    difficulty=np.array([abs(x["ab"]) for x in events])
    weights=np.exp(-difficulty/.04)
    weights*=np.array([3. if x["flipped"] or (x["boq"]<=0<x["ab"]) else 1. for x in events])
    weights/=weights.sum()
    plan=[]
    for offset in range(min(CONFIG["refresh"],CONFIG["steps"]-begin)):
        chosen=[]
        tuples=[]
        if offset%2:
            for ix in rng.choice(len(events),2,replace=False,p=weights):
                row=events[int(ix)]
                chosen.extend(x//4 for x in (row["q"],*row["p"],*row["n"]))
                tuples.append(row)
        chosen=list(dict.fromkeys(chosen))
        while len(chosen)<CONFIG["batch_places"]:
            x=int(rng.integers(CONFIG["train_places"]))
            if x not in chosen:chosen.append(x)
        mapping={4*x+v:4*i+v for i,x in enumerate(chosen) for v in range(4)}
        targets=[dict(q=mapping[t["q"]],p=[mapping[x] for x in t["p"]],
                      n=[mapping[x] for x in t["n"]],flipped=t["flipped"]) for t in tuples]
        size=int(rng.choice((20,20,22,23)))
        shift=float(rng.choice((0.,-.02,.02))) if size!=20 else 0.
        plan.append(dict(places=chosen,targets=targets,size=size,shift=shift))
    return plan,dict(active_places=len(places),events=len(events),errors=sum(x["ab"]<=0 for x in events),
                     rescued=sum(x["boq"]<=0<x["ab"] for x in events),
                     flipped=sum(x["flipped"] for x in events)),previous


def ema_update(ema,arm):
    with torch.no_grad():
        for key,value in arm.state_dict().items():
            if value.is_floating_point():ema[key].mul_(CONFIG["ema"]).add_(value,alpha=1.-CONFIG["ema"])
            else:ema[key].copy_(value)


def monitor(model,arm,bank):
    places=list(range(CONFIG["train_places"],CONFIG["train_places"]+CONFIG["monitor_places"]))
    ids,ab,abc=encode_pool(model,arm,bank,places)
    # GSV-only complete local gallery, all four views with self matches excluded.
    z=torch.from_numpy(abc).cuda()
    correct=0
    gaps=[]
    for start in range(0,len(ids),32):
        sim=z[start:start+32]@z.T
        q=np.arange(start,start+len(sim))
        same=q[:,None]//4==np.arange(len(ids))[None,:]//4
        same[q[:,None]==np.arange(len(ids))[None,:]]=False
        eligible=first.distance_metres(bank[2][ids[q]],bank[2][ids])>=50.
        positive=torch.from_numpy(same).cuda()
        negative=torch.from_numpy(eligible).cuda()
        gap=sim.masked_fill(~positive,-2.).amax(1)-sim.masked_fill(~negative,-2.).amax(1)
        correct+=int((gap>0).sum())
        gaps.extend(gap.cpu().tolist())
    return dict(queries=len(ids),correct=correct,mean_margin=float(np.mean(gaps)),
                near_margin=float(np.mean(sorted(gaps)[:32])))


def train(model,bank):
    trials={name:make_arm(model,kind,seed) for name,(kind,seed) in ARMS.items()}
    initial={name:zero_check(model,trial[0],bank) for name,trial in trials.items()}
    legacy.write(OUT/"zero_start.json",initial)
    diagnostic_path=OUT/"gradient_preflight.json"
    if not diagnostic_path.exists():
        diagnostics={}
        monitor_places=list(range(CONFIG["train_places"],CONFIG["train_places"]+CONFIG["batch_places"]))
        batch=packed(bank,monitor_places,23,.01)
        for name in ("a42","ab42","abc42"):
            probe,probe_opt=make_arm(model,*ARMS[name])
            loss=first.VPRLossFunction().cuda()
            diagnostics[name]=[update(model,(probe,probe_opt),batch,[],step,loss,ARMS[name][0])
                               for step in (1,2,3)]
            del probe,probe_opt
        legacy.write(diagnostic_path,diagnostics)
        print("GSV preflight passed",diagnostics,flush=True)
    emata={name:{k:torch.zeros_like(v) for k,v in trial[0].state_dict().items()} for name,trial in trials.items()}
    path=OUT/"training.pt"
    start,trace,previous=0,[],{}
    if path.exists():
        state=torch.load(path,weights_only=True,map_location="cpu")
        start,trace,previous=state["step"],state["trace"],state["previous"]
        for name,(arm,opt) in trials.items():
            arm.load_state_dict(state["weights"][name])
            opt.load_state_dict(state["optimizers"][name])
            for key in emata[name]:emata[name][key].copy_(state["ema"][name][key])
    loss_fn=first.VPRLossFunction().cuda()
    for begin in range(start//CONFIG["refresh"]*CONFIG["refresh"],CONFIG["steps"],CONFIG["refresh"]):
        plan_path=OUT/f"schedule_{begin:04}.json"
        if plan_path.exists():plan=legacy.read(plan_path)["batches"]
        else:
            assert start<=begin
            plan,diagnostic,previous=mining(model,trials["abc42"][0],bank,begin,previous)
            legacy.write(plan_path,dict(batches=plan,mining=diagnostic,previous=previous))
            print("GSV mining",begin,diagnostic,flush=True)
        previous=legacy.read(plan_path)["previous"]
        for step,row in enumerate(plan,begin+1):
            if step<=start:continue
            batch=packed(bank,row["places"],row["size"],row["shift"])
            entry={}
            for name,(arm,opt) in trials.items():
                decay=.25+.75*.5*(1.+math.cos(math.pi*(step-1)/(CONFIG["steps"]-1)))
                warmup=min(1.,step/max(1,round(.05*CONFIG["steps"])))
                for group in opt.param_groups:group["lr"]=group["initial_lr"]*warmup*decay
                entry[name]=update(model,(arm,opt),batch,row["targets"],step,loss_fn,ARMS[name][0])
                ema_update(emata[name],arm)
            trace.append(entry)
            if step<=3 or step%16==0:
                print("step",step,"/",CONFIG["steps"],entry,flush=True)
                v3.save_atomic(path,dict(step=step,trace=trace,previous=previous,
                      weights={k:v[0].state_dict() for k,v in trials.items()},
                      optimizers={k:v[1].state_dict() for k,v in trials.items()},ema=emata))
        diagnostic={name:monitor(model,trial[0],bank) for name,trial in trials.items()}
        legacy.write(OUT/f"gsv_monitor_{begin+len(plan):04}.json",diagnostic)
        print("GSV monitor",begin+len(plan),diagnostic,flush=True)
    legacy.write(OUT/"train.json",dict(steps=CONFIG["steps"],trace=trace))
    arms={}
    correction=1.-CONFIG["ema"]**CONFIG["steps"]
    for name,(arm,_) in trials.items():
        arms[name]=arm.eval()
        smooth=deepcopy(arm).eval()
        normalized={k:(v/correction if v.is_floating_point() else v) for k,v in emata[name].items()}
        smooth.load_state_dict(normalized)
        arms[name+"_ema"]=smooth
    return arms


@torch.inference_mode()
def rank(values,q,g,truth):
    out={}
    for name,array in values.items():
        all_top=[]
        for begin in range(0,len(q),32):
            queries=torch.from_numpy(array[q[begin:begin+32]]).cuda()
            score=queries.new_full((len(queries),20),-torch.inf)
            indices=torch.zeros((len(queries),20),device="cuda",dtype=torch.long)
            for offset in range(0,len(g),512):
                sims=queries@torch.from_numpy(array[g[offset:offset+512]]).cuda().T
                vals,ids=sims.topk(min(20,sims.shape[1]))
                score,picks=torch.cat((score,vals),dim=1).topk(20)
                indices=torch.cat((indices,ids+offset),dim=1).gather(1,picks)
            all_top.extend(indices.cpu().tolist())
        out[name]=np.asarray([[np.isin(row[:k],gt).any() for k in (1,5,10,20)]
                              for row,gt in zip(all_top,truth)])
    return out


@torch.inference_mode()
def evaluate(model,arms):
    from scipy.stats import binomtest
    directory=OUT/"evaluation"
    directory.mkdir(exist_ok=True)
    # Every model and seed has finished all updates before this function is entered.
    for size in (322,280):
        for choice in p.DATASETS:
            path=directory/f"{choice}_{size}.json"
            if path.exists():continue
            if choice=="pitts-test":
                ds=PittsburghDataset(Path("datasets/pitts30k-test"),replication.old.res.input_transform(size))
            else:
                target="pitts" if choice=="pitts-val" else "msls"
                ds=next(x for x in p.public.s.retrieval.benchmark_datasets(size)
                        if target in str(getattr(x,"dataset_name",type(x).__name__)).lower())
            q=np.arange(ds.num_references,len(ds));g=np.arange(ds.num_references)
            values={name:np.empty((len(ds),12288),np.float32) for name in ("boq",*arms)}
            for step,(images,ids) in enumerate(DataLoader(ds,batch_size=2,num_workers=4),1):
                layers=p.public.region.selected_features(model,images.cuda())
                values["boq"][ids.numpy()]=model.readout(layers[-1]).cpu().numpy()
                for name,arm in arms.items():
                    enhanced,_=arm.features(layers)
                    z=model.readout(enhanced) if arm.c is None else p.public.c.read(model.visual.aggregator,enhanced,arm.c)
                    values[name][ids.numpy()]=z.cpu().numpy()
                if step==1 or step%1000==0:print("evaluation",choice,size,int(ids[-1])+1,"/",len(ds),flush=True)
            hits=rank(values,q,g,ds.ground_truth)
            np.savez_compressed(directory/f"{choice}_{size}_hits.npz",**hits)
            def paired(a,b):
                gain=int((hits[b][:,0]&~hits[a][:,0]).sum());lost=int((hits[a][:,0]&~hits[b][:,0]).sum())
                return dict(gained=gain,lost=lost,net=gain-lost,
                            p=float(binomtest(gain,gain+lost,.5).pvalue) if gain+lost else 1.)
            pairs=[("boq","a42"),("a42","ab42"),("ab42","abc42")]
            result=dict(size=size,queries=len(q),recall_at=[1,5,10,20],
                        results={name:dict(correct=v.sum(0).tolist(),recall=v.mean(0).tolist()) for name,v in hits.items()},
                        paired={b+"_vs_"+a:paired(a,b) for a,b in pairs},
                        ema_paired={name:paired(name,name+"_ema") for name in ARMS})
            legacy.write(path,result)
            print("evaluation result",choice,size,result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    os.chdir(ROOT)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p.public.s.budget.GPU:
        raise RuntimeError("Unexpected physical GPU")
    if torch.cuda.mem_get_info()[0]<2800*1024**2:
        raise RuntimeError("Need 2800 MiB available after CUDA initialization")
    torch.cuda.set_per_process_memory_fraction(.11)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True,warn_only=False)
    with OUT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        open_contract(OUT,dict(config=CONFIG,arms=ARMS,code=legacy.code_hash(Path(__file__))))
        model=make_model()
        frozen=legacy.tensor_hash(model.visual)
        bank=cache(model)
        if args.prepare_only:return
        arms=train(model,bank)
        assert legacy.tensor_hash(model.visual)==frozen
        legacy.write(OUT/"frozen_hash.json",dict(before=frozen,after=legacy.tensor_hash(model.visual)))
        del bank
        torch.cuda.empty_cache()
        evaluate(model,arms)


if __name__=="__main__":
    main()
