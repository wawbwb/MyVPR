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
OUT=Path("logs/chapter3_joint_unified_v2")
CONFIG=dict(train_places=4096,monitor_places=128,steps=1536,batch_places=16,
            refresh=256,active_places=1536,patch_cap=.035,budget=.024,
            b_local=.25,anchor=.02,keep=.03,ema=.995,seed=42113)
ARMS={"a42":["a",42],"ab42":["ab",42],"abc42":["abc",42],
      "abc43":["abc",43],"abc44":["abc",44]}
RATES=(2e-4,8e-4,2.5e-4)
CONFIG.update(score_temperature=.5, region_alpha=.4, budget20=.009,
              focal_error=4,focal_safe=4, native_grids=[20,23], c_ramp=.20)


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
        weights=expand_regions(self.weights(last).unflatten(1,(4,4))[:,None],last.shape[-2:],1.)
        proposal=rho*norm*(last.shape[1]**-.5)*raw.tanh()*weights
        # Projection is exactly identity below each ceiling. No repeated rsqrt damping.
        local_scale=(CONFIG['patch_cap']*norm/proposal.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)
        local=proposal*local_scale
        upper=rho*last.flatten(1).norm(dim=1)
        scale=(upper/local.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp(max=1.)
        return local*scale[:,None,None,None]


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


@torch.no_grad()
def cache(model):
    settings=p.public.s
    data,index,_=settings.rules.context(settings.rules.settings(True))
    candidates=np.arange(len(index['train_indices']))
    chosen=np.random.default_rng(CONFIG['seed']).choice(candidates,
        CONFIG['train_places']+CONFIG['monitor_places'],replace=False).tolist()
    directory=Path('logs/chapter3_joint_unified_v2/gsv');directory.mkdir(parents=True,exist_ok=True)
    open_contract(directory,dict(places=chosen,train_count=CONFIG['train_places'],
        monitor_count=CONFIG['monitor_places'],official_hash=legacy.tensor_hash(model.visual),
        native_pixel_sizes=[280,322],feature_dtype='float16',views_seed=99))
    rows=4*len(chosen)
    from scripts.resnet_module_transfer import input_transform
    banks={}
    for size in (280,322):
        grid=size//14;folder=directory/str(grid);folder.mkdir(exist_ok=True)
        data.transform=input_transform(size)
        def mapped(name,shape,dtype=np.float32):
            path=folder/name
            return np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=shape)
        maps=tuple(mapped(f'l{k}.npy',(rows,768,grid,grid),np.float16) for k in (8,10,12))
        desc=mapped('boq.npy',(rows,12288));gps=mapped('gps.npy',(rows,2),np.float64)
        path=folder/'progress.json';cursor=legacy.read(path)['cursor'] if path.exists() else 0
        if cursor<rows:
            assert cursor%32==0
            plan=[chosen[i:i+8] for i in range(cursor//4,len(chosen),8)]
            loader=DataLoader(v3.PlaceBatches(data,index['train_indices'],plan),batch_size=None,num_workers=4)
            for step,(images,ids,xy) in enumerate(loader,1):
                assert images.shape[-2:]==(size,size)
                gps[cursor:cursor+len(images)]=xy.numpy()
                for pixels in images.split(2):
                    layers=p.public.region.selected_features(model,pixels.cuda())
                    for target,value in zip(maps,layers):
                        assert value.shape[-2:]==(grid,grid)
                        target[cursor:cursor+len(pixels)]=value.cpu().half().numpy()
                    desc[cursor:cursor+len(pixels)]=model.readout(layers[-1]).cpu().numpy()
                    cursor+=len(pixels)
                if step%16==0 or cursor==rows:
                    for target in (*maps,desc,gps):target.flush()
                    legacy.write(path,dict(cursor=cursor,total=rows,native_pixels=size))
                    print('cache',grid,cursor,'/',rows,flush=True)
        banks[grid]=(maps,desc,gps)
    np.testing.assert_array_equal(banks[20][2],banks[23][2])
    return banks


def from_ids(bank,ids,size):
    arrays,_,coords=bank[size]
    ids=np.asarray(ids,dtype=np.int64)
    chunks=[tuple(torch.from_numpy(x[ids[i:i+2]].copy()) for x in arrays)
            for i in range(0,len(ids),2)]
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
    keep=(F.relu(old.clamp(max=.03)-now)*(old>0)).mean()
    anchored=(z-base).square().sum(1).mean()
    return first.gps_filtered_retrieval(loss_fn,z,labels,coords)+.15*rank+.15*keep+.02*anchored


def c_loss(z,ab,base,targets):
    # Each row is q, two positives, three distinct gallery negatives.
    z,ab,base=(x.reshape(len(targets),6,-1) for x in (z,ab,base))
    def terms(v):
        sim=(v[:,:1]*v[:,1:]).sum(-1)
        return sim[:,:2].amax(1)-sim[:,2:].amax(1),sim[:,2:].amax(1)
    old,old_neg=terms(base);enhanced,enhanced_neg=terms(ab);now,now_neg=terms(z)
    flipped=(enhanced>0)&(now.detach()<=0)
    wrong=enhanced<=0
    fix=(F.softplus((.005-now)/.025)*wrong).sum()/wrong.sum().clamp_min(1)
    safe=(old>0)|(enhanced>0);newly=(old<=0)&(enhanced>0)
    weight=1.+2.*(newly|flipped).float()
    target=torch.maximum(old,enhanced).clamp(max=.025)
    denom=(safe*weight).sum().clamp_min(1)
    keep=(F.relu(target-now)*safe*weight).sum()/denom
    # Dual-reference positive protection above; preserve the AB rival ceiling.
    reference_neg=enhanced_neg
    inflate=(F.relu(now_neg-reference_neg-.001)*safe*weight).sum()/denom
    stay=(z-ab).square().sum(-1).mean()
    return fix+35.*keep+20.*inflate+2.*stay,dict(queries=len(now),wrong=int(wrong.sum()),
        rescued=int(newly.sum()),flipped=int(flipped.sum()),fix=float(fix.detach()),
        keep=float(keep.detach()),inflate=float(inflate.detach()),stay=float(stay.detach()))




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
    for chunk,grad in zip(features,dc.split(2)):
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
    target=local_targets(features,base,labels,coords) if kind!='a' else None
    opt.zero_grad(set_to_none=True)
    bounds=torch.zeros(2,device='cuda');b_sum=0.;contrast=[];image_ratios=[]
    for i,(chunk,grad) in enumerate(zip(features,dz.split(2))):
        layers=tuple(x.cuda().float() for x in chunk)
        enhanced,delta=arm.features(layers)
        model.readout(enhanced).backward(grad)
        if target is not None:
            score=arm.b.scores(layers[-1])/CONFIG['score_temperature']
            loss=F.kl_div(F.log_softmax(score,dim=1),target[2*i:2*i+len(score)],reduction='batchmean')
            (CONFIG['b_local']*loss*len(score)/len(labels)).backward()
            b_sum+=float(loss.detach())*len(score)/len(labels)
        with torch.no_grad():
            last=layers[-1]
            current=torch.stack(((delta.norm(dim=1)/last.norm(dim=1).clamp_min(1e-12)).max(),
                (delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).max()))
            bounds=torch.maximum(bounds,current)
            image_ratios.extend((delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).cpu().tolist())
            contrast.extend(arm.b.weights(last).std(1,unbiased=False).cpu().tolist())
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
    for start in range(0,len(ids),2):
        layers=tuple(torch.from_numpy(x[ids[start:start+2]].copy()).cuda().float() for x in bank[size][0])
        feature,_=arm.features(layers)
        ab=model.readout(feature)
        abc=p.public.c.read(model.visual.aggregator,feature,arm.c) if arm.c is not None else ab
        results[0].append(ab.cpu().numpy());results[1].append(abc.cpu().numpy())
    return ids,np.concatenate(results[0]),np.concatenate(results[1])


@torch.inference_mode()
def mining(model,arm,bank,begin,name):
    rng=np.random.default_rng(CONFIG['seed']+begin)
    places=rng.choice(CONFIG['train_places'],CONFIG['active_places'],replace=False)
    ids,ab,abc=encode_pool(model,arm,bank,places)
    base=np.asarray(bank[23][1][ids]);coords=bank[23][2][ids]
    events=[]
    # Exactly one reference per place in each gallery; remaining three views query it.
    for view in range(4):
        refs=np.arange(view,len(ids),4)
        queries=np.flatnonzero(np.arange(len(ids))%4!=view)
        libs=[torch.from_numpy(z[refs]).cuda() for z in (base,ab,abc)]
        for start in range(0,len(queries),48):
            qq=queries[start:start+48]
            valid=first.distance_metres(coords[qq],coords[refs])>=50.
            valid&=ids[qq,None]//4!=ids[None,refs]//4
            ok=torch.from_numpy(valid).cuda()
            top=[];gaps=[]
            for z,lib in zip((base,ab,abc),libs):
                score=torch.from_numpy(z[qq]).cuda()@lib.T
                vals,ix=score.masked_fill(~ok,-torch.inf).topk(4,dim=1)
                if not bool(torch.isfinite(vals).all()):raise RuntimeError('Insufficient GPS-valid rivals')
                top.append(refs[ix.cpu().numpy()])
                positive=qq//4*4+view
                gaps.append((z[qq]*z[positive]).sum(1)-vals[:,0].cpu().numpy())
            for i,q in enumerate(qq):
                old,enhanced,current=(float(x[i]) for x in gaps)
                if enhanced>0 and not (enhanced<.08 or old<=0 or current<=0):continue
                pos=[int(q//4*4+view)]+[int(q//4*4+v) for v in range(4) if v not in (view,q%4)][:1]
                # Preserve exact gallery margins for pool membership, use union rivals for loss.
                rivals=list(dict.fromkeys([int(top[k][i][0]) for k in (1,2,0)]+[int(n) for part in (top[2][i],top[1][i],top[0][i]) for n in part]))
                tuple_ab=float((ab[q]*ab[pos]).sum(1).max()-(ab[q]*ab[rivals[:4]]).sum(1).max())
                if enhanced<=0 and tuple_ab>0:continue
                events.append(dict(q=int(ids[q]),p=ids[pos].tolist(),n=ids[top[2][i]].tolist(),rivals=ids[rivals[:4]].tolist(),
                    boq=old,ab=enhanced,abc=current,flipped=enhanced>0 and current<=0,
                    view=view,tuple_ab=tuple_ab,pool='error' if enhanced<=0 else 'safe'))
    errors=[x for x in events if x['pool']=='error'];safe=[x for x in events if x['pool']=='safe']
    value=dict(seed_arm=name,step=begin,active_places=len(places),errors=len(errors),safe=len(safe),
        rescued=sum(x['boq']<=0<x['ab'] for x in safe),flipped=sum(x['flipped'] for x in safe),
        events=events,protocol='4 single-view galleries; error pool also verifies two-positive tuple margin <=0')
    legacy.write(OUT/f'focal_{name}_{begin:04}.json',value)
    if not errors or not safe:raise RuntimeError('Empty focal pool; no substitution with easy or public samples')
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
            # Top two always retained; rotate third among remaining Top-4 candidates.
            negatives=row['rivals'][:2]+[row['rivals'][2+(step%2)]]
            assert len(set((row['q'],*row['p'],*negatives)))==6
            rows.extend((row['q'],*row['p'],*negatives));metadata.append(row)
    return from_ids(bank,rows,size),metadata




def ema_update(ema,arm):
    with torch.no_grad():
        for key,value in arm.state_dict().items():
            if value.is_floating_point():ema[key].mul_(CONFIG["ema"]).add_(value,alpha=1.-CONFIG["ema"])
            else:ema[key].copy_(value)


@torch.no_grad()
def monitor(model,arm,bank):
    places=list(range(CONFIG['train_places'],CONFIG['train_places']+CONFIG['monitor_places']))
    ids,ab,abc=encode_pool(model,arm,bank,places)
    base=np.asarray(bank[23][1][ids])
    def gaps(array):
        z=torch.from_numpy(array).cuda();out=[]
        for start in range(0,len(ids),32):
            sim=z[start:start+32]@z.T;q=np.arange(start,start+len(sim))
            same=q[:,None]//4==np.arange(len(ids))[None,:]//4
            same[q[:,None]==np.arange(len(ids))[None,:]]=False
            eligible=first.distance_metres(bank[23][2][ids[q]],bank[23][2][ids])>=50.
            eligible&=ids[q,None]//4!=ids[None,:]//4
            pos=torch.from_numpy(same).cuda();neg=torch.from_numpy(eligible).cuda()
            out.extend((sim.masked_fill(~pos,-2.).amax(1)-sim.masked_fill(~neg,-2.).amax(1)).cpu().tolist())
        return np.asarray(out)
    ref=gaps(base);enhanced=gaps(ab);current=gaps(abc);near=np.argsort(ref)[:32]
    def stats(v):
        return dict(queries=len(v),correct=int((v>0).sum()),mean_margin=float(v.mean()),near_margin=float(v[near].mean()))
    return dict(boq=stats(ref),ab=stats(enhanced),abc=stats(current),near_queries=ids[near].tolist())


@torch.inference_mode()
def real_pixel_zero_check(model,trials):
    settings=p.public.s
    data,index,_=settings.rules.context(settings.rules.settings(True))
    contract=legacy.read(Path('logs/chapter3_joint_unified_v2/gsv/contract.json'))
    place=contract['places'][CONFIG['train_places']]
    from scripts.resnet_module_transfer import input_transform
    result={}
    for size in (280,322):
        data.transform=input_transform(size)
        images,_,_=v3.PlaceBatches(data,index['train_indices'],[[place]])[0]
        layers=p.public.region.selected_features(model,images[:2].cuda())
        base=model.readout(layers[-1]);rows={}
        for name,(arm,_) in trials.items():
            enhanced,delta=arm.features(layers)
            z=model.readout(enhanced) if arm.c is None else p.public.c.read(model.visual.aggregator,enhanced,arm.c)
            error=float((z-base).abs().max())
            assert error<1e-6 and not bool(delta.any())
            assert z.shape==(2,12288)
            torch.testing.assert_close(z.norm(dim=1),torch.ones(2,device='cuda'),rtol=0,atol=1e-6)
            rows[name]=dict(error=error,dimension=12288)
        result[str(size)]=rows
    legacy.write(OUT/'pixel_zero_start.json',result)


@torch.no_grad()
def b_diagnostic(arm,bank):
    batch=packed(bank,range(CONFIG['train_places'],CONFIG['train_places']+CONFIG['monitor_places']),23)
    features,coords,labels,ids=batch
    base=torch.from_numpy(bank[23][1][ids].copy()).cuda()
    target=local_targets(features,base,labels,coords)
    scores=torch.cat([arm.b.scores(x[-1].cuda().float()) for x in features])
    weights=1.-CONFIG['region_alpha']+CONFIG['region_alpha']*16.*(scores/CONFIG['score_temperature']).softmax(1)
    kl=float(F.kl_div(F.log_softmax(scores/CONFIG['score_temperature'],dim=1),target,reduction='batchmean'))
    return dict(held_kl=kl,weight_std=float(weights.std(1,unbiased=False).mean()),
        weight_min=float(weights.min()),weight_max=float(weights.max()))


def train(model,bank,smoke=False):
    names=['a42','ab42','abc42'] if smoke else list(ARMS)
    trials={name:make_arm(model,*ARMS[name]) for name in names}
    legacy.write(OUT/'zero_start.json',{name:zero_check(model,trial[0],bank) for name,trial in trials.items()})
    real_pixel_zero_check(model,trials)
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
    rng=np.random.default_rng(CONFIG['seed']+885)
    main_plan=[dict(places=rng.choice(CONFIG['train_places'],CONFIG['batch_places'],replace=False).tolist(),
                    size=20 if i%4==3 else 23) for i in range(CONFIG['steps'])]
    open_contract(OUT/'main_schedule',dict(batches=main_plan,independent_of_model=True))
    loss_fn=first.VPRLossFunction().cuda()
    for begin in range(start//CONFIG['refresh']*CONFIG['refresh'],CONFIG['steps'],CONFIG['refresh']):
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
        for step in range(max(start,begin)+1,min(begin+CONFIG['refresh'],CONFIG['steps'])+1):
            tick=time.time();row=main_plan[step-1]
            batch=packed(bank,row['places'],row['size']);entry={}
            for name,(arm,opt) in trials.items():
                decay=.25+.75*.5*(1.+math.cos(math.pi*(step-1)/(CONFIG['steps']-1)))
                warmup=min(1.,step/max(1,round(.05*CONFIG['steps'])))
                for group in opt.param_groups:group['lr']=group['initial_lr']*warmup*decay
                focal=focal_batch(bank,pools[name],ARMS[name][1],step) if arm.c is not None else None
                entry[name]=update(model,(arm,opt),batch,focal,step,loss_fn,ARMS[name][0])
                ema_update(emata[name],arm)
            if step<=3 or step==CONFIG['steps']:
                left,right=trials['ab42'][0],trials['abc42'][0]
                for part in ('a','b'):
                    for key,value in getattr(left,part).state_dict().items():
                        assert torch.equal(value,getattr(right,part).state_dict()[key]),('C affected AB',part,key)
                entry['matched_ab42_abc42']=True
            entry['seconds']=time.time()-tick;trace.append(entry)
            if step<=3 or step%16==0 or step==CONFIG['steps']:
                print('step',step,'/',CONFIG['steps'],entry,flush=True)
                v3.save_atomic(path,dict(step=step,trace=trace,
                    weights={k:v[0].state_dict() for k,v in trials.items()},
                    optimizers={k:v[1].state_dict() for k,v in trials.items()},ema=emata))
                legacy.write(OUT/'progress.json',dict(step=step,total=CONFIG['steps'],seconds=entry['seconds']))
        diagnostic={name:dict(retrieval=monitor(model,trial[0],bank),regions=b_diagnostic(trial[0],bank))
                    for name,trial in trials.items()}
        legacy.write(OUT/f'gsv_monitor_{min(begin+CONFIG["refresh"],CONFIG["steps"]):04}.json',diagnostic)
        print('GSV monitor',diagnostic,flush=True)
    legacy.write(OUT/'train.json',dict(steps=CONFIG['steps'],trace=trace))
    arms={};correction=1.-CONFIG['ema']**CONFIG['steps']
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
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    os.chdir(ROOT)
    global OUT
    if args.smoke:
        OUT=OUT/"gsv_smoke"
        CONFIG.update(steps=3,active_places=1536)
    OUT.mkdir(parents=True,exist_ok=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p.public.s.budget.GPU:
        raise RuntimeError("Unexpected physical GPU")
    if torch.cuda.mem_get_info()[0]<2800*1024**2:
        raise RuntimeError("Need 2800 MiB available after CUDA initialization")
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True,warn_only=False)
    with Path("/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock").open("a") as physical_lock, OUT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(physical_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.prepare_only:
            open_contract(OUT,dict(config=CONFIG,arms=ARMS,code=legacy.code_hash(Path(__file__)),rates=list(RATES)))
        if not args.prepare_only:
            source_paths=['scripts/chapter3_joint_unified_v2.py','scripts/chapter3_joint_unified_v2_run.py',
                'scripts/chapter3_joint_unified_v2_report.py','src/models/conditional_complement.py',
                'src/models/conv_residual_ablation.py','src/models/hcen_ablation.py','src/models/hcen_followup.py',
                'src/models/hcen_vpr.py','src/models/chapter3_joint.py','scripts/chapter3_c_query_region_ranking.py',
                'src/slgd_mid_supervision.py','scripts/chapter3_c_online_rank_protection.py']
            manifest={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in source_paths}
            previous=OUT/'source_manifest.json'
            if previous.exists():assert legacy.read(previous)==manifest
            else:
                legacy.write(previous,manifest)
                for name in source_paths:
                    dest=OUT/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes((ROOT/name).read_bytes())
        model=make_model()
        frozen=legacy.tensor_hash(model.visual)
        bank=cache(model)
        if args.prepare_only:return
        arms=train(model,bank,smoke=args.smoke)
        assert legacy.tensor_hash(model.visual)==frozen
        legacy.write(OUT/"frozen_hash.json",dict(before=frozen,after=legacy.tensor_hash(model.visual)))
        if not args.smoke:
            from scripts import chapter3_joint_unified_v2_report as report
            legacy.write(OUT/'gsv_acceptance.json',report.engineering_acceptance())
        del bank
        torch.cuda.empty_cache()
        if not args.smoke:
            evaluate(model,arms)
            from scripts import chapter3_joint_unified_v2_report as report
            report.main()


if __name__=="__main__":
    main()
