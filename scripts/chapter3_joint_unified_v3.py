"""Single-run CRG/RBRA/DRA with GSV-only mining and fixed final evaluation."""
from copy import deepcopy
import argparse
import fcntl
import math
import hashlib
import json
import time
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
BASE_OUT=Path("logs/chapter3_joint_unified_v3")
OUT=BASE_OUT
CACHE_ROOT=Path("logs/chapter3_joint_unified_v2/gsv")
RUN_STEPS=1536
MICRO=8
CONFIG=dict(train_places=4096,monitor_places=128,steps=1536,batch_places=16,
            refresh=256,active_places=4096,patch_cap=.035,budget=.022,
            b_local=.02,anchor=.05,keep=.03,ema=.995,seed=42113)
ARMS={"a42":["a",42],"ab42":["ab",42],"abc42":["abc",42],
      "abc43":["abc",43],"abc44":["abc",44]}
RATES=(2e-4,5e-4,2.5e-4)
CONFIG.update(score_temperature=.5, region_alpha=.35, budget20=.009,
              focal_error=4,focal_safe=4, native_grids=[20,23], c_ramp=.20, gain=.25, pilot_steps=512, microbatch=MICRO,
              c_error_threshold=.005,c_fix_threshold=.002,c_preserve_tolerance=.0015)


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


class CRG(nn.Module):
    """Fresh native ConvMixer anchor sees L12 only; cross-depth is parallel."""
    def __init__(self,source):
        super().__init__()
        from src.models.conditional_complement import ConditionalComplement
        for name in ('norms','projections','stages','up'):
            self.add_module(name,getattr(source,name))
        self.complement=ConditionalComplement()
        nn.init.zeros_(self.up.weight)
        for stage in self.stages:
            assert not bool(stage.conv_mixer.out.weight.any())

    def forward(self,layers):
        last=layers[-1];b,_,h,w=last.shape
        tokens=last.flatten(2).transpose(1,2)
        aligned=[proj(norm(tokens)).transpose(1,2).reshape(b,-1,h,w)
                 for norm,proj in zip(self.norms,self.projections)]
        first=self.stages[0](aligned[0],aligned[1])
        anchor=self.up(self.stages[1](first,aligned[2]))
        addition,_=self.complement(layers)
        return anchor+addition


class RBRA(nn.Module):
    def __init__(self,adaptive):
        super().__init__()
        self.scorer=nn.Sequential(nn.Linear(768,32),nn.GELU(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.scorer[-1].weight)
        self.scorer.requires_grad_(adaptive)
        self.adaptive=adaptive

    def scores(self,last):
        return self.scorer(region_maps(last)).squeeze(-1)

    def weights(self,last):
        return 1.-CONFIG['region_alpha']+CONFIG['region_alpha']*16.*F.softmax(
            self.scores(last)/CONFIG['score_temperature'],dim=1)

    def budget(self,grid):
        if grid not in (20,23):raise ValueError('Native 20/23 grids only')
        return CONFIG['budget20'] if grid==20 else CONFIG['budget']

    def forward(self,last,raw):
        norm=last.norm(dim=1,keepdim=True)
        rho=self.budget(last.shape[-1])
        base_vec=CONFIG['gain']*norm*(last.shape[1]**-.5)*raw
        weights=expand_regions(self.weights(last).unflatten(1,(4,4))[:,None],last.shape[-2:],1.)
        weighted=base_vec*weights
        ratio=((base_vec.square().sum((1,2,3))+1e-8)/
               (weighted.square().sum((1,2,3))+1e-8)).sqrt()
        candidate=weighted*ratio[:,None,None,None]
        patch_ratio=candidate.norm(dim=1,keepdim=True)/(CONFIG['patch_cap']*norm).clamp_min(1e-12)
        local=candidate*(1.+patch_ratio.pow(4)).pow(-.25)
        image_ratio=local.flatten(1).norm(dim=1)/(rho*last.flatten(1).norm(dim=1)).clamp_min(1e-12)
        return local*(1.+image_ratio.pow(4)).pow(-.25)[:,None,None,None]


class DRA(p.public.c.SharedRouter):
    def __init__(self,channels,blocks):
        super().__init__(channels,blocks)
        self.image_gate=nn.Sequential(nn.Linear(channels*2,32),nn.GELU(),nn.Linear(32,1),nn.Sigmoid())

    def regions(self,feature):
        crop,_=center(feature)
        tiles=F.adaptive_avg_pool2d(crop,4).flatten(2)
        summary=torch.cat((tiles.mean(2),tiles.std(2,unbiased=False)),1)
        self.current_gate=self.image_gate(summary)
        return super().regions(crop)

    def bias(self,regions,query,block,size):
        q=F.normalize(self.query[block](query),dim=-1).mean(1,keepdim=True)
        k=F.normalize(self.key[block](regions),dim=-1)
        mask=.75*self.scale[block].tanh()*self.current_gate[:,:,None]*(q@k.transpose(1,2))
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
    from src.models.conv_residual_ablation import build_model
    fresh=build_model(model.visual,"rms_tanh",seed)
    a=CRG(fresh.neck)
    del fresh
    b=RBRA(kind!="a")
    agg=model.visual.aggregator
    c=DRA(agg.proj_c.in_channels,agg.boqs) if kind=="abc" else None
    arm=legacy.JointAdapter(a,b,c,cross_layer=True).cuda()
    arm.a.requires_grad_(True)
    if c is not None:nn.init.zeros_(c.scale)
    groups=[]
    for part,rate in zip((arm.a,arm.b,arm.c),RATES):
        if part is not None:
            params=[x for x in part.parameters() if x.requires_grad]
            if params:groups.append(dict(params=params,lr=rate,initial_lr=rate))
    return arm,torch.optim.AdamW(groups,weight_decay=.001)


def cache_signature():
    names=['contract.json']+[f'{grid}/{name}' for grid in (20,23)
        for name in ('l8.npy','l10.npy','l12.npy','boq.npy','gps.npy','progress.json')]
    return {name:dict(size=(CACHE_ROOT/name).stat().st_size,mtime_ns=(CACHE_ROOT/name).stat().st_mtime_ns)
            for name in names}


@torch.no_grad()
def cache(model):
    contract=legacy.read(CACHE_ROOT/'contract.json')
    assert contract['train_count']==CONFIG['train_places']==4096
    assert contract['monitor_count']==CONFIG['monitor_places']==128
    assert len(contract['places'])==4224 and len(set(contract['places']))==4224
    assert contract['native_pixel_sizes']==[280,322] and contract['feature_dtype']=='float16'
    assert legacy.tensor_hash(model.visual)==contract['official_hash']
    banks={}
    for grid in (20,23):
        folder=CACHE_ROOT/str(grid)
        assert legacy.read(folder/'progress.json')['cursor']==16896
        arrays=tuple(np.load(folder/f'l{k}.npy',mmap_mode='r') for k in (8,10,12))
        desc=np.load(folder/'boq.npy',mmap_mode='r');gps=np.load(folder/'gps.npy',mmap_mode='r')
        for x in arrays:assert x.shape==(16896,768,grid,grid) and x.dtype==np.float16 and not x.flags.writeable
        assert desc.shape==(16896,12288) and not desc.flags.writeable
        assert gps.shape==(16896,2) and not gps.flags.writeable
        banks[grid]=(arrays,desc,gps)
    np.testing.assert_array_equal(banks[20][2],banks[23][2])
    reuse=dict(cache_root=str(CACHE_ROOT),contract_sha256=legacy.sha(CACHE_ROOT/'contract.json'),
        official_hash=contract['official_hash'],signature=cache_signature(),mmap_mode='r',new_encoder_passes=0)
    legacy.write(OUT/'cache_reuse.json',reuse)
    return banks


@torch.inference_mode()
def canonical_base(model,bank):
    # Derived descriptors from existing FP16 maps, never re-extract DINO features.
    # Original native-FP32 BoQ descriptors remain untouched and drive the main schedule.
    folder=BASE_OUT/'shared';folder.mkdir(parents=True,exist_ok=True)
    open_contract(folder/'precision',dict(cache_contract=legacy.sha(CACHE_ROOT/'contract.json'),
        official_hash=legacy.tensor_hash(model.visual),microbatch=MICRO,precision='fp16 maps -> fp32 BoQ'))
    path=folder/'boq_cached_feature_23.npy';progress=folder/'base_progress.json'
    if path.exists() and progress.exists() and legacy.read(progress)['rows']==16896:
        return np.load(path,mmap_mode='r')
    array=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=(16896,12288))
    start=legacy.read(progress)['rows'] if progress.exists() else 0
    for i in range(start,16896,MICRO):
        last=torch.from_numpy(bank[23][0][-1][i:i+MICRO].copy()).cuda().float()
        z=model.readout(last)
        assert bool(torch.isfinite(z).all()) and z.shape[1]==12288
        torch.testing.assert_close(z.norm(dim=1),torch.ones(len(z),device='cuda'),rtol=0,atol=1e-6)
        array[i:i+len(z)]=z.cpu().numpy()
        if (i+len(z))%256==0 or i+len(z)==16896:
            array.flush();legacy.write(progress,dict(rows=i+len(z),total=16896,backbone_passes=0))
    del array
    return np.load(path,mmap_mode='r')


@torch.no_grad()
def hard_main_plan(bank):
    folder=BASE_OUT/'shared';folder.mkdir(parents=True,exist_ok=True)
    table_path=folder/'boq_top8_rivals.json'
    spec=dict(train_places=4096,steps=CONFIG['steps'],seed=CONFIG['seed'],pairs=6,random_places=4,
        gps_min=50.,cache_contract=legacy.sha(CACHE_ROOT/'contract.json'),grid_cycle=[23,23,23,20])
    if table_path.exists():
        value=legacy.read(table_path);assert value['spec']==spec
        rivals=np.asarray(value['rivals']);difficulty=np.asarray(value['difficulty'])
    else:
        desc=bank[23][1][:16384];coords=bank[23][2][:16384]
        z=torch.from_numpy(np.asarray(desc).copy()).cuda()
        rivals=[];difficulty=[]
        for begin in range(0,4096,32):
            stop=min(begin+32,4096);q=np.arange(4*begin,4*stop)
            score=(z[q]@z.T).cpu().numpy()
            positives=q[:,None]//4*4+np.arange(4)[None,:]
            own=score[np.arange(len(q))[:,None],positives]
            own[np.arange(4)[None,:]==q[:,None]%4]=np.inf
            weakest=own.min(1)
            # Every view pair must satisfy the GPS exclusion, as in rival_table.
            safe=first.distance_metres(coords[q],coords).reshape(stop-begin,4,4096,4).min(axis=(1,3))>=50.
            safe[np.arange(stop-begin),np.arange(begin,stop)]=False
            popularity=(score-weakest[:,None]).reshape(stop-begin,4,4096,4).max(axis=(1,3))
            popularity=np.where(safe,popularity,-np.inf)
            assert (safe.sum(1)>=8).all()
            rivals.extend(np.argsort(-popularity,axis=1,kind='stable')[:,:8].tolist())
            difficulty.extend(popularity.max(1).tolist())
        legacy.write(table_path,dict(spec=spec,rivals=rivals,difficulty=difficulty))
        rivals=np.asarray(rivals);difficulty=np.asarray(difficulty)
        print('BoQ Top8 rival table complete',flush=True)
    rng=np.random.default_rng(CONFIG['seed']+885)
    probability=np.exp(-np.abs(difficulty)/.05);probability/=probability.sum()
    plan=[]
    for step in range(CONFIG['steps']):
        pairs=[];chosen=[]
        for attempt in range(1000):
            anchor=int(rng.choice(4096,p=probability))
            if anchor in chosen:continue
            options=[int(x) for x in rivals[anchor] if x not in chosen]
            if not options:continue
            rival=int(rng.choice(options));pairs.append([anchor,rival]);chosen.extend((anchor,rival))
            if len(pairs)==6:break
        assert len(pairs)==6
        random=rng.choice(np.setdiff1d(np.arange(4096),chosen),4,replace=False).tolist()
        places=chosen+random;assert len(set(places))==16
        plan.append(dict(places=places,pairs=pairs,random_places=random,size=20 if step%4==3 else 23))
    open_contract(folder/'main_schedule',dict(spec=spec,rival_sha=legacy.sha(table_path),batches=plan))
    return plan


def from_ids(bank,ids,size):
    arrays,_,coords=bank[size]
    ids=np.asarray(ids,dtype=np.int64)
    chunks=[tuple(torch.from_numpy(x[ids[i:i+MICRO]].copy()) for x in arrays)
            for i in range(0,len(ids),MICRO)]
    return chunks,coords[ids],torch.as_tensor(ids//4,device='cuda'),ids


def packed(bank,places,size,shift=0.):
    assert shift==0.,'No frozen feature interpolation/grid_sample'
    ids=(np.asarray(places)[:,None]*4+np.arange(4)).ravel()
    return from_ids(bank,ids,size)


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
    keep=(F.relu(old.clamp(max=.04)-now)*(old>0)).sum()/(old>0).sum().clamp_min(1)
    anchored=(z-base).square().sum(1).mean()
    return first.gps_filtered_retrieval(loss_fn,z,labels,coords)+.15*rank+.25*keep+.05*anchored


def c_loss(z,ab,base,targets):
    # Each row is q, two positives, three distinct gallery negatives.
    z,ab,base=(x.reshape(len(targets),6,-1) for x in (z,ab,base))
    def terms(v):
        sim=(v[:,:1]*v[:,1:]).sum(-1)
        return sim[:,0]-sim[:,2:].amax(1),sim[:,2:].amax(1)
    old,old_neg=terms(base);enhanced,enhanced_neg=terms(ab);now,now_neg=terms(z)
    flipped=(enhanced>0)&(now.detach()<=0)
    wrong=enhanced<=CONFIG['c_fix_threshold']
    fix=(F.softplus((.005-now)/.025)*wrong).sum()/wrong.sum().clamp_min(1)
    safe=(old>0)|(enhanced>0);newly=(old<=0)&(enhanced>0)
    weight=1.+2.*(newly|flipped).float()
    target=torch.maximum(old,enhanced)-CONFIG['c_preserve_tolerance']
    denom=(safe*weight).sum().clamp_min(1)
    keep=(F.relu(target-now)*safe*weight).sum()/denom
    # Dual-reference positive protection above; preserve the AB rival ceiling.
    reference_neg=enhanced_neg
    inflate=(F.relu(now_neg-reference_neg-.001)*safe*weight).sum()/denom
    stay=(z-ab).square().sum(-1).mean()
    return fix+35.*keep+20.*inflate+2.*stay,dict(queries=len(now),wrong=int((enhanced<=0).sum()),fix_eligible=int(wrong.sum()),
        rescued=int(newly.sum()),flipped=int(flipped.sum()),fix=float(fix.detach()),
        keep=float(keep.detach()),keep_active=bool(keep.detach()>0),
        safe_queries=int(safe.sum()),safe_margin_change=float(((now-enhanced)*safe).sum().detach()/safe.sum().clamp_min(1)),
        inflate=float(inflate.detach()),stay=float(stay.detach()))




@torch.no_grad()
def local_targets(features,base,labels,coords):
    grids=torch.cat([region_maps(x[-1].cuda().float()) for x in features])
    pos,neg=masks(labels,coords)
    sim=base@base.T
    positives=sim.masked_fill(~pos,-torch.inf).topk(3,dim=1).indices
    negative_values,negatives=sim.masked_fill(~neg,-torch.inf).topk(3,dim=1)
    positive=torch.stack([(grids@grids[positives[:,j]].transpose(1,2)).amax(2) for j in range(3)]).mean(0)
    negative=torch.stack([(grids@grids[negatives[:,j]].transpose(1,2)).amax(2) for j in range(3)]).mean(0)
    score=positive-negative
    std=score.std(1,keepdim=True,unbiased=False)
    valid=(std.squeeze(1)>.03)&torch.isfinite(negative_values).all(1)&(pos.sum(1)==3)
    standardized=(score-score.mean(1,keepdim=True))/std.clamp_min(.02)
    return standardized.clamp(-3.,3.).softmax(1),valid


def c_update(model,arm,focal,step):
    batch,targets=focal
    features,coords,labels,ids=batch
    ab_parts=[];base_parts=[];final_parts=[]
    with torch.no_grad():
        for chunk in features:
            layers=tuple(x.cuda().float() for x in chunk)
            enhanced,_=arm.features(layers)
            ab_parts.append(model.readout(enhanced));base_parts.append(model.readout(layers[-1]))
            final_parts.append(p.public.c.read(model.visual.aggregator,enhanced,arm.c))
    ab=torch.cat(ab_parts);base=torch.cat(base_parts)
    final=torch.cat(final_parts).requires_grad_(True)
    extra,events=c_loss(final,ab,base,targets)
    factor=.05+.95*.5*(1.-math.cos(math.pi*min(1.,step/(CONFIG['c_ramp']*CONFIG['steps']))))
    dc,=torch.autograd.grad(factor*extra,final)
    # No C gradient enters A/B, including through the image gate.
    ab_parameters=list(arm.a.parameters())+list(arm.b.parameters())
    before=[None if x.grad is None else x.grad.detach().clone() for x in ab_parameters]
    for chunk,grad in zip(features,dc.split(MICRO)):
        with torch.no_grad():
            layers=tuple(x.cuda().float() for x in chunk)
            enhanced,_=arm.features(layers)
        z=p.public.c.read(model.visual.aggregator,enhanced.detach(),arm.c)
        z.backward(grad)
    if step<=2:
        for prior,x in zip(before,ab_parameters):
            if prior is None:assert x.grad is None
            else:torch.testing.assert_close(prior,x.grad,rtol=0,atol=0)
    return float(extra.detach()),events,factor


def update(model,trial,batch,focal,step,loss_fn,kind):
    arm,opt=trial;features,coords,labels,ids=batch
    ab_parts=[];base_parts=[]
    with torch.no_grad():
        for chunk in features:
            layers=tuple(x.cuda().float() for x in chunk)
            enhanced,_=arm.features(layers)
            ab_parts.append(model.readout(enhanced));base_parts.append(model.readout(layers[-1]))
    ab=torch.cat(ab_parts).requires_grad_(True);base=torch.cat(base_parts)
    common=ab_loss(ab,base,labels,coords,loss_fn)
    dz,=torch.autograd.grad(common,ab)
    teacher=local_targets(features,base,labels,coords) if kind!='a' else None
    target,teacher_valid=teacher if teacher is not None else (None,None)
    opt.zero_grad(set_to_none=True)
    bounds=torch.zeros(2,device='cuda');b_sum=0.;contrast=[];image_ratios=[]
    b_parameters=[x for x in arm.b.scorer.parameters() if x.requires_grad]
    aux_grad=[torch.zeros_like(x) for x in b_parameters]
    for i,(chunk,grad) in enumerate(zip(features,dz.split(MICRO))):
        layers=tuple(x.cuda().float() for x in chunk)
        enhanced,delta=arm.features(layers)
        model.readout(enhanced).backward(grad)
        if target is not None:
            score=arm.b.scores(layers[-1])/CONFIG['score_temperature']
            offset=MICRO*i
            per_image=F.kl_div(F.log_softmax(score,dim=1),target[offset:offset+len(score)],reduction='none').sum(1)
            valid=teacher_valid[offset:offset+len(score)]
            loss=(per_image*valid).sum()/teacher_valid.sum().clamp_min(1)
            before_aux=[torch.zeros_like(x) if x.grad is None else x.grad.detach().clone() for x in b_parameters]
            (CONFIG['b_local']*loss).backward()
            for total,previous,parameter in zip(aux_grad,before_aux,b_parameters):
                if parameter.grad is not None:total.add_(parameter.grad.detach()-previous)
            b_sum+=float(loss.detach())
        with torch.no_grad():
            last=layers[-1]
            current=torch.stack(((delta.norm(dim=1)/last.norm(dim=1).clamp_min(1e-12)).max(),
                (delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).max()))
            bounds=torch.maximum(bounds,current)
            image_ratios.extend((delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).cpu().tolist())
            contrast.extend(arm.b.weights(last).std(1,unbiased=False).cpu().tolist())
    b_retrieval_norm=sum(float((x.grad.detach()-g).square().sum()) for x,g in zip(b_parameters,aux_grad) if x.grad is not None)**.5
    b_aux_norm=sum(float(g.square().sum()) for g in aux_grad)**.5
    extra,events,factor=None,None,0.
    if arm.c is not None:
        assert focal is not None
        extra,events,factor=c_update(model,arm,focal,step)
    parts={'a_up':arm.a.up,'a_conv':arm.a.stages,'a_condition':arm.a.complement,'b_head':arm.b.scorer}
    if arm.c is not None:parts.update(c_project=arm.c.project,c_gate=arm.c.image_gate)
    check={name:sum(float(x.grad.square().sum()) for x in module.parameters() if x.grad is not None)**.5
        for name,module in parts.items()}
    if arm.c is not None:check['c_scale']=float(arm.c.scale.grad.norm())
    if step==1:
        assert check['a_up']>0
        if arm.c is not None:assert check['c_scale']>0
    if step==2:
        assert check['a_conv']>0
        if kind!='a':assert check['b_head']>0
        if arm.c is not None:assert check['c_project']>0 and check['c_gate']>0
    norms=[float(nn.utils.clip_grad_norm_(g['params'],1.,error_if_nonfinite=True)) for g in opt.param_groups]
    assert float(bounds[0])<=CONFIG['patch_cap']+1e-6
    assert float(bounds[1])<=arm.b.budget(features[0][-1].shape[-1])+1e-6
    opt.step()
    return dict(ab_loss=float(common.detach()),b_local=b_sum,c_loss=extra,events=events,
        gradients=norms,parts=check,bounds=bounds.tolist(),c_weight=factor,
        b_retrieval_gradient_norm=b_retrieval_norm,b_aux_gradient_norm=b_aux_norm,
        teacher_valid_fraction=float(teacher_valid.float().mean()) if teacher_valid is not None else None,
        weight_std=float(np.mean(contrast)),residual_image_mean=float(np.mean(image_ratios)),
        residual_image_min=float(np.min(image_ratios)),grid=features[0][-1].shape[-1])




@torch.inference_mode()
def zero_check(model,arm,bank):
    start=4*CONFIG["train_places"]
    errors=[]
    for size in (20,23):
        layers=tuple(torch.from_numpy(x[start:start+2].copy()).cuda().float() for x in bank[size][0])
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
def encode_pool(model,arm,bank,places,size=23):
    ids=(np.asarray(places)[:,None]*4+np.arange(4)).ravel()
    results=[[],[]]
    for start in range(0,len(ids),MICRO):
        layers=tuple(torch.from_numpy(x[ids[start:start+MICRO]].copy()).cuda().float() for x in bank[size][0])
        feature,_=arm.features(layers)
        ab=model.readout(feature)
        abc=p.public.c.read(model.visual.aggregator,feature,arm.c) if arm.c is not None else ab
        results[0].append(ab.cpu().numpy());results[1].append(abc.cpu().numpy())
    return ids,np.concatenate(results[0]),np.concatenate(results[1])


@torch.inference_mode()
def mining(model,arm,bank,begin,name):
    places=np.arange(CONFIG['train_places'])
    ids,ab,abc=encode_pool(model,arm,bank,places)
    base=np.asarray(bank['canonical23'][:16384]);coords=bank[23][2][ids]
    events=[];max_gap_error=0.
    for view in range(4):
        refs=np.arange(view,len(ids),4);queries=np.flatnonzero(np.arange(len(ids))%4!=view)
        libs=[torch.from_numpy(z[refs]).cuda() for z in (base,ab,abc)]
        for start in range(0,len(queries),48):
            qq=queries[start:start+48]
            valid=first.distance_metres(coords[qq],coords[refs])>=50.
            valid&=ids[qq,None]//4!=ids[None,refs]//4
            ok=torch.from_numpy(valid).cuda();top=[];gaps=[]
            for z,lib in zip((base,ab,abc),libs):
                vals,ix=(torch.from_numpy(z[qq]).cuda()@lib.T).masked_fill(~ok,-torch.inf).topk(4,dim=1)
                assert bool(torch.isfinite(vals).all())
                top.append(refs[ix.cpu().numpy()])
                positive=qq//4*4+view
                gaps.append((z[qq]*z[positive]).sum(1)-vals[:,0].cpu().numpy())
            for i,q in enumerate(qq):
                old,enhanced,current=(float(x[i]) for x in gaps)
                is_error=enhanced<=CONFIG['c_error_threshold']
                if not is_error and not (enhanced<.08 or old<=0<enhanced or enhanced>0>=current):continue
                pos=[int(q//4*4+view)]+[int(q//4*4+v) for v in range(4) if v not in (view,q%4)][:1]
                # Include all three reference-space argmax rivals in the same six-tuple.
                rivals=list(dict.fromkeys([int(top[k][i][0]) for k in (1,2,0)]+
                    [int(n) for part in (top[2][i],top[1][i],top[0][i]) for n in part]))[:3]
                for z,gap in zip((base,ab,abc),(old,enhanced,current)):
                    exact=float((z[q]*z[pos[0]]).sum()-(z[q]*z[rivals]).sum(1).max())
                    max_gap_error=max(max_gap_error,abs(exact-gap))
                    assert abs(exact-gap)<2e-6,(name,q,view,exact,gap)
                events.append(dict(q=int(ids[q]),p=ids[pos].tolist(),n=ids[top[2][i]].tolist(),rivals=ids[rivals].tolist(),
                    boq=old,ab=enhanced,abc=current,flipped=enhanced>0>=current,
                    view=view,pool='error' if is_error else 'safe'))
    errors=[x for x in events if x['pool']=='error'];safe=[x for x in events if x['pool']=='safe']
    value=dict(seed_arm=name,step=begin,active_places=4096,errors=len(errors),safe=len(safe),
        error_unique_queries=len({x['q'] for x in errors}),error_unique_places=len({x['q']//4 for x in errors}),
        rescued=sum(x['boq']<=0<x['ab'] for x in safe),flipped=sum(x['flipped'] for x in safe),
        max_gallery_tuple_margin_error=max_gap_error,events=events,
        protocol='4 single-view galleries, single target positive, every space argmax rival retained')
    legacy.write(OUT/f'focal_{name}_{begin:04}.json',value)
    if not errors or not safe:raise RuntimeError('Empty focal pool; no substitution with public data')
    return value


def focal_batch(bank,pools,seed,step,size=23):
    rng=np.random.default_rng(CONFIG['seed']+seed*100000+step)
    rows=[];metadata=[]
    for category,count in (('error',CONFIG['focal_error']),('safe',CONFIG['focal_safe'])):
        events=[x for x in pools['events'] if x['pool']==category]
        weights=np.exp(-np.abs([x['ab'] for x in events])/.03)
        if category=='safe':weights*=np.array([4. if x['flipped'] or x['boq']<=0<x['ab'] else 1. for x in events])
        weights/=weights.sum()
        for ix in rng.choice(len(events),count,replace=True,p=weights):
            row=events[int(ix)]
            # Preserve AB, ABC and BoQ argmax rivals; target positive is always first.
            negatives=row['rivals'][:3]
            assert len(set((row['q'],*row['p'],*negatives)))==6
            rows.extend((row['q'],*row['p'],*negatives));metadata.append(row)
    return from_ids(bank,rows,size),metadata




def ema_update(ema,arm):
    with torch.no_grad():
        for key,value in arm.state_dict().items():
            if value.is_floating_point():ema[key].mul_(CONFIG["ema"]).add_(value,alpha=1.-CONFIG["ema"])
            else:ema[key].copy_(value)


@torch.inference_mode()
def gallery_margins(array,bank,top_indices=False):
    coords=bank[23][2];margins=[];queries=[];views=[];rivals=[]
    for view in range(4):
        refs=np.arange(view,16896,4)
        qq=np.array([q for q in range(16384,16896) if q%4!=view])
        library=torch.from_numpy(np.asarray(array[refs]).copy()).cuda()
        for start in range(0,len(qq),48):
            q=qq[start:start+48]
            valid=first.distance_metres(coords[q],coords[refs])>=50.
            valid&=q[:,None]//4!=refs[None,:]//4
            scores=torch.from_numpy(np.asarray(array[q]).copy()).cuda()@library.T
            neg,ix=scores.masked_fill(~torch.from_numpy(valid).cuda(),-torch.inf).max(1)
            target=q//4*4+view
            positive=torch.from_numpy((array[q]*array[target]).sum(1)).cuda()
            margins.extend((positive-neg).cpu().tolist());queries.extend(q.tolist());views.extend([view]*len(q))
            rivals.extend(refs[ix.cpu().numpy()].tolist())
    assert len(margins)==1536
    return np.asarray(margins),dict(queries=queries,views=views,negative_ids=rivals)


@torch.inference_mode()
def monitor_reference(bank):
    path=BASE_OUT/'shared/monitor_reference.json'
    if path.exists():return legacy.read(path)
    canonical,ids=gallery_margins(bank['canonical23'],bank)
    native,_=gallery_margins(bank[23][1],bank)
    near=np.argsort(np.abs(canonical),kind='stable')[:128]
    def stats(v):return dict(queries=len(v),correct=int((v>0).sum()),mean_margin=float(v.mean()),near_margin=float(v[near].mean()))
    value=dict(protocol='heldout 128 places only query; 4224 places single-view gallery; GPS>=50m negatives',
        near_indices=near.tolist(),base_margins=canonical.tolist(),native_margins=native.tolist(),
        base=stats(canonical),native_base=stats(native),query_ids=ids['queries'],reference_views=ids['views'],
        precision='primary BoQ/AB/ABC all read same cached FP16 features in FP32; native BoQ also audited')
    legacy.write(path,value)
    print('GSV 4224-gallery baseline',value['base'],value['native_base'],flush=True)
    return value


@torch.inference_mode()
def monitor(model,arm,bank,encoded=None):
    ref=monitor_reference(bank)
    if encoded is None:encoded=encode_pool(model,arm,bank,np.arange(4224))
    _,ab,abc=encoded
    enhanced,ids=gallery_margins(ab,bank)
    current,_=gallery_margins(abc,bank) if arm.c is not None else (enhanced,ids)
    base=np.asarray(ref['base_margins']);near=np.asarray(ref['near_indices'])
    def stats(v):return dict(queries=1536,correct=int((v>0).sum()),mean_margin=float(v.mean()),near_margin=float(v[near].mean()))
    safe=(base>0)|(enhanced>0)
    return dict(boq=ref['base'],boq_native=ref['native_base'],ab=stats(enhanced),abc=stats(current),
        safe_queries=int(safe.sum()),safe_margin_change=float((current[safe]-enhanced[safe]).mean()),
        safe_drop_gt_tolerance_fraction=float((current[safe]<enhanced[safe]-.0015).mean()),
        c_gained=int(((current>0)&(enhanced<=0)).sum()),c_lost=int(((current<=0)&(enhanced>0)).sum()),
        base_margins=base.tolist(),ab_margins=enhanced.tolist(),abc_margins=current.tolist(),
        query_ids=ids['queries'],reference_views=ids['views'],near_indices=near.tolist())


@torch.inference_mode()
def monitor_all(model,trials,bank,step):
    out={}
    for name,(arm,_) in trials.items():
        if name=='ab42':continue
        encoded=encode_pool(model,arm,bank,np.arange(4224))
        out[name]=dict(retrieval=monitor(model,arm,bank,encoded),regions=b_diagnostic(arm,bank))
        if name=='abc42':
            abarm=trials['ab42'][0]
            for part in ('a','b'):
                for key,value in getattr(arm,part).state_dict().items():
                    assert torch.equal(value,getattr(abarm,part).state_dict()[key])
            abencoded=(encoded[0],encoded[1],encoded[1])
            out['ab42']=dict(retrieval=monitor(model,abarm,bank,abencoded),regions=b_diagnostic(abarm,bank))
        print('GSV hard monitor',step,name,{k:out[name]['retrieval'][k] for k in ('boq','ab','abc')},flush=True)
    return out


@torch.no_grad()
def b_diagnostic(arm,bank):
    batch=packed(bank,range(CONFIG['train_places'],CONFIG['train_places']+CONFIG['monitor_places']),23)
    features,coords,labels,ids=batch
    base=torch.from_numpy(np.asarray(bank['canonical23'][ids]).copy()).cuda()
    target,valid=local_targets(features,base,labels,coords)
    scores=torch.cat([arm.b.scores(x[-1].cuda().float()) for x in features])
    weights=1.-CONFIG['region_alpha']+CONFIG['region_alpha']*16.*(scores/CONFIG['score_temperature']).softmax(1)
    per=F.kl_div(F.log_softmax(scores/CONFIG['score_temperature'],dim=1),target,reduction='none').sum(1)
    return dict(held_kl=float((per*valid).sum()/valid.sum().clamp_min(1)),
        valid_fraction=float(valid.float().mean()),weight_std=float(weights.std(1,unbiased=False).mean()),
        weight_min=float(weights.min()),weight_max=float(weights.max()))


def train(model,bank,pilot=False,smoke=False):
    names=['a42','ab42','abc42'] if pilot or smoke else list(ARMS)
    trials={name:make_arm(model,*ARMS[name]) for name in names}
    legacy.write(OUT/'zero_start.json',{name:zero_check(model,trial[0],bank) for name,trial in trials.items()})
    initial={name:b_diagnostic(trial[0],bank) for name,trial in trials.items()}
    legacy.write(OUT/'b_initial.json',initial)
    emata={name:{k:torch.zeros_like(v) for k,v in trial[0].state_dict().items()} for name,trial in trials.items()}
    path=OUT/'training.pt';start=0;trace=[]
    if path.exists():
        state=torch.load(path,weights_only=True,map_location='cpu')
        start,trace=state['step'],state['trace']
        for name,(arm,opt) in trials.items():
            arm.load_state_dict(state['weights'][name]);opt.load_state_dict(state['optimizers'][name])
            for key in emata[name]:emata[name][key].copy_(state['ema'][name][key])
    main_plan=hard_main_plan(bank)
    loss_fn=first.VPRLossFunction().cuda()
    for begin in range(start//CONFIG['refresh']*CONFIG['refresh'],RUN_STEPS,CONFIG['refresh']):
        pools={}
        for name,(arm,_) in trials.items():
            if arm.c is None:continue
            poolpath=OUT/f'focal_{name}_{begin:04}.json'
            if poolpath.exists():pools[name]=legacy.read(poolpath)
            else:
                assert start<=begin
                print('mining',name,begin,flush=True)
                pools[name]=mining(model,arm,bank,begin,name)
            print('focal pool',name,begin,{k:len([x for x in pools[name]['events'] if x['pool']==k]) for k in ('error','safe')},flush=True)
        for step in range(max(start,begin)+1,min(begin+CONFIG['refresh'],RUN_STEPS)+1):
            tick=time.time();row=main_plan[step-1]
            batch=packed(bank,row['places'],row['size']);entry={}
            for name,(arm,opt) in trials.items():
                decay=.25+.75*.5*(1.+math.cos(math.pi*(step-1)/(CONFIG['steps']-1)))
                warmup=min(1.,step/max(1,round(.05*CONFIG['steps'])))
                for group in opt.param_groups:group['lr']=group['initial_lr']*warmup*decay
                focal=focal_batch(bank,pools[name],ARMS[name][1],step) if arm.c is not None else None
                entry[name]=update(model,(arm,opt),batch,focal,step,loss_fn,ARMS[name][0])
                ema_update(emata[name],arm)
            if step<=3 or step==RUN_STEPS:
                left,right=trials['ab42'][0],trials['abc42'][0]
                for part in ('a','b'):
                    for key,value in getattr(left,part).state_dict().items():
                        assert torch.equal(value,getattr(right,part).state_dict()[key]),('C affected AB',part,key)
                entry['matched_ab42_abc42']=True
            entry['seconds']=time.time()-tick;trace.append(entry)
            if step<=3 or step%16==0 or step==RUN_STEPS:
                print('step',step,'/',RUN_STEPS,entry,flush=True)
                v3.save_atomic(path,dict(step=step,trace=trace,
                    weights={k:v[0].state_dict() for k,v in trials.items()},
                    optimizers={k:v[1].state_dict() for k,v in trials.items()},ema=emata))
                legacy.write(OUT/'progress.json',dict(step=step,total=RUN_STEPS,seconds=entry['seconds']))
        diagnostic=monitor_all(model,trials,bank,min(begin+CONFIG['refresh'],RUN_STEPS))
        legacy.write(OUT/f"gsv_monitor_{min(begin+CONFIG['refresh'],RUN_STEPS):04}.json",diagnostic)
        legacy.write(OUT/'train.json',dict(steps=min(begin+CONFIG['refresh'],RUN_STEPS),trace=trace))
    legacy.write(OUT/'train.json',dict(steps=RUN_STEPS,trace=trace))
    arms={};correction=1.-CONFIG['ema']**RUN_STEPS
    for name,(arm,_) in trials.items():
        arms[name]=arm.eval()
        if arm.c is not None:arm.c.current_gate=None
        smooth=deepcopy(arm).eval()
        smooth.load_state_dict({k:(v/correction if v.is_floating_point() else v) for k,v in emata[name].items()})
        arms[name+'_ema']=smooth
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
    assert OUT==BASE_OUT and RUN_STEPS==1536
    gate=legacy.read(BASE_OUT/'pilot_acceptance.json')
    assert gate['passed'], 'Public evaluation forbidden: GSV pilot gate not passed'
    state=torch.load(OUT/'training.pt',weights_only=True,map_location='cpu')
    assert state['step']==1536 and set(state['weights'])==set(ARMS)
    del state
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
            for step,(images,ids) in enumerate(DataLoader(ds,batch_size=MICRO,num_workers=4),1):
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


def sealed_signature():
    files=['scripts/chapter3_joint_unified.py','scripts/chapter3_joint_unified_v2.py',
        'logs/chapter3_joint_unified_v2/review_analysis.md','logs/chapter3_joint_unified_v2/focal_abc42_0000.json',
        'logs/chapter3_joint_unified_v1/selected/train.json','logs/chapter3_joint_unified_v2/train.json']
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}


def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only',action='store_true')
    modes.add_argument('--smoke',action='store_true')
    modes.add_argument('--gsv-pilot',action='store_true')
    args=parser.parse_args()
    os.chdir(ROOT)
    global OUT,RUN_STEPS
    if args.smoke:OUT=BASE_OUT/'gsv_smoke';RUN_STEPS=3
    elif args.gsv_pilot:OUT=BASE_OUT/'gsv_pilot';RUN_STEPS=CONFIG['pilot_steps']
    OUT.mkdir(parents=True,exist_ok=True)
    if not (args.prepare_only or args.smoke or args.gsv_pilot):
        gate=legacy.read(BASE_OUT/'pilot_acceptance.json')
        assert gate['passed'], 'GSV pilot acceptance required'
        assert gate['core_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        for name,digest in gate['source_manifest'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=p.public.s.budget.GPU:raise RuntimeError('Unexpected physical GPU')
    if torch.cuda.mem_get_info()[0]<10000*1024**2:raise RuntimeError('Need 10000MiB free for fixed microbatch8 recipe; no CPU fallback')
    torch.cuda.set_per_process_memory_fraction(.60)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True,warn_only=False)
    with Path('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock').open('a') as gpu_lock, OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=sealed_signature();cache_before=cache_signature()
        if not args.prepare_only:
            open_contract(OUT,dict(config=CONFIG,arms=ARMS,code=legacy.code_hash(Path(__file__)),rates=list(RATES),run_steps=RUN_STEPS,
                phase='smoke' if args.smoke else 'gsv-pilot' if args.gsv_pilot else 'formal',cache_contract=legacy.sha(CACHE_ROOT/'contract.json')))
            source_paths=['scripts/chapter3_joint_unified_v3.py','scripts/chapter3_joint_unified_v3_run.py',
                'scripts/chapter3_joint_unified_v3_report.py','scripts/chapter3_joint_unified_v3_checks.py',
                'src/models/conditional_complement.py','src/models/conv_residual_ablation.py','src/models/hcen_ablation.py',
                'src/models/hcen_followup.py','src/models/hcen_vpr.py','src/models/chapter3_joint.py',
                'scripts/chapter3_c_query_region_ranking.py','src/slgd_mid_supervision.py']
            manifest={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_paths}
            path=OUT/'source_manifest.json'
            if path.exists():assert legacy.read(path)==manifest
            else:
                legacy.write(path,manifest)
                for name in source_paths:
                    dest=OUT/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
        model=make_model();frozen=legacy.tensor_hash(model.visual)
        bank=cache(model)
        bank['canonical23']=canonical_base(model,bank)
        hard_main_plan(bank);monitor_reference(bank)
        if args.prepare_only:
            assert sealed_signature()==before and cache_signature()==cache_before
            legacy.write(OUT/'preparation_complete.json',dict(complete=True,old_files_unchanged=True,no_encoder_feature_extraction=True))
            return
        arms=train(model,bank,pilot=args.gsv_pilot,smoke=args.smoke)
        assert legacy.tensor_hash(model.visual)==frozen
        assert sealed_signature()==before and cache_signature()==cache_before
        legacy.write(OUT/'frozen_hash.json',dict(before=frozen,after=legacy.tensor_hash(model.visual)))
        legacy.write(OUT/'readonly_audit.json',dict(sealed_before=before,sealed_after=sealed_signature(),
            cache_before=cache_before,cache_after=cache_signature(),passed=True))
        from scripts import chapter3_joint_unified_v3_report as report
        report.write_gsv_acceptance(OUT,RUN_STEPS,pilot=args.gsv_pilot)
        del bank;torch.cuda.empty_cache()
        if args.gsv_pilot or args.smoke:return
        evaluate(model,arms)
        report.main()


if __name__=='__main__':main()
