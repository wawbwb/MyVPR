"""Fine-tune shared attention with refreshed full-gallery protection negatives."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_dual_reference_training as dual

c,s,region,d,mining,fixed=dual.c,dual.s,dual.region,dual.d,dual.mining,dual.fixed
OUT=Path('logs/chapter3_c_online_rank_protection_v1')
STEPS,REFRESH=320,80


@torch.no_grad()
def encode(agg,features,router):
    return torch.cat([c.read(agg,part.cuda().float(),router) for part in features.split(8)])


@torch.no_grad()
def mine(z,example,coords,views):
    q=example[:,0]
    n_places=len(z)//4
    refs=(np.arange(n_places)[:,None]*4+views).ravel()
    gallery=z[refs]
    rows=[]
    for a in q.split(96):
        query=a.cpu().numpy()
        valid=fixed.distance_metres(coords[query],coords[refs])>=25
        valid &= query[:,None]//4!=refs[None,:]//4
        scores=(z[a]@gallery.T).masked_fill(~torch.from_numpy(valid).cuda(),-torch.inf)
        rows.append(torch.from_numpy(refs).cuda()[scores.topk(2).indices])
    return torch.cat(rows)


@torch.no_grad()
def refresh(agg,features,router,base,examples,coords,previous):
    z=encode(agg,features,router)
    parts=examples.chunk(len(fixed.PARTITIONS))
    candidates=torch.cat([mine(z,part,coords,views) for part,views in zip(parts,fixed.PARTITIONS)])
    q,p=examples[:,0],examples[:,1:3]
    original=(base[q,None]*base[p]).sum(2).max(1).values-(base[q]*base[examples[:,3]]).sum(1)
    margin=(z[q,None]*z[p]).sum(2).max(1).values-(z[q]*z[candidates[:,0]]).sum(1)
    flipped=(original>0)&(margin<=0)
    return candidates,flipped,dict(flips=int(flipped.sum()),
                                switched=int((candidates[:,0]!=previous[:,0]).sum()))


def fit(agg,features,base,examples,coords,seed,state,online,initial):
    torch.manual_seed(seed)
    router=c.SharedRouter(features.shape[1],agg.boqs).cuda()
    router.load_state_dict(state)
    opt=torch.optim.AdamW(router.parameters(),lr=.00025)
    q,p=examples[:,0],examples[:,1:3]
    old_n=examples[:,3:]
    baseline=(base[q,None]*base[p]).sum(2).max(1).values-(base[q]*base[old_n[:,0]]).sum(1)
    correct=baseline>0
    priority=-baseline.abs()/.04
    error_distribution=priority.masked_fill(correct,-torch.inf).softmax(0)
    current,flips,log=initial
    trace=[dict(step=0,**log)]
    rng=torch.Generator(device='cuda').manual_seed(992+seed)
    for step in range(STEPS):
        if step and online and step%REFRESH==0:
            current,flips,log=refresh(agg,features,router,base,examples,coords,current)
            trace.append(dict(step=step,**log))
        protection=(priority+3*flips).masked_fill(~correct,-torch.inf).softmax(0)
        a=torch.multinomial(protection,2,True,generator=rng)
        b=torch.multinomial(error_distribution,2,True,generator=rng)
        take=torch.cat((a,b))
        negative=torch.cat((current[take],old_n[take,:1]),dim=1)
        # If the archived and refreshed candidates coincide, keep a third distinct rival.
        replacement=torch.where((current[take]==old_n[take,:1]).any(1),old_n[take,1],negative[:,-1])
        replacement=torch.where((current[take]==replacement[:,None]).any(1),old_n[take,2],replacement)
        negative=torch.cat((negative[:,:2],replacement[:,None]),dim=1)
        rows=torch.cat((q[take,None],p[take],negative),dim=1)
        z=c.read(agg,features[rows.cpu()].flatten(0,1).cuda().float(),router).reshape(4,6,-1)
        scores=(z[:,:1]*z[:,1:]).sum(2)
        sp,sn=scores[:,:2],scores[:,2:]
        margin=sp.max(1).values-sn.max(1).values
        keep=F.relu(baseline[a].clamp(max=.02)-margin[:2]).mean()
        old_scores=(base[q[a],None]*base[negative[:2]]).sum(2)
        inflate=F.relu((sn[:2]-old_scores).amax(1)-.001).mean()
        loss=(F.softplus(-margin[2:]/.025).mean()+35*keep+20*inflate
              +2*(z-base[rows]).square().sum(2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(router.parameters(),1.)
        opt.step()
    n,f,log=refresh(agg,features,router,base,examples,coords,current)
    trace.append(dict(step=STEPS,**log))
    return router.eval(),trace


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>5500*1024**2
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    predictor=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ix in zip(schedule,bank['batches']) for r,l in zip(ix[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    train=torch.load(mining.OUT/'train_bank.pt',weights_only=True,mmap=True)
    places=train['gallery'].numpy()
    base=train['banks']['base'].cuda()
    coords=bank['coords'][mining.images(places)].numpy()
    with np.load(mining.OUT/'train_events.npz') as old,torch.no_grad():
        examples=dual.build_examples(base,coords,places,old['anchors'][:350])
    size=2*350
    assert len(examples)==size*len(fixed.PARTITIONS)
    features=None
    with torch.no_grad():
        for i,(place,(images,_,meta)) in enumerate(zip(places,d.loader(torch.from_numpy(places),ds,labels))):
            start=int(place)*4
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][start:start+4],rtol=0,atol=0)
            z=c.prior.extract(model,predictor,images[0],list(range(start,start+4)))
            if features is None:
                features=torch.empty((len(base),*z.shape[1:]),dtype=torch.float16)
            features[4*i:4*i+4]=z.cpu().half()
            if (i+1)%300==0:
                print('training places encoded',i+1,'/',len(places),flush=True)
    source=torch.load(dual.OUT/'weights.pt',weights_only=True,map_location='cpu')
    heads,diagnostics={},{}
    for seed in mining.SEEDS:
        initial=c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
        baseline_state=source[f'single_{seed}']
        initial.load_state_dict(baseline_state)
        original=refresh(agg,features,initial,base,examples,coords,examples[:,3:5])
        del initial
        for arm,online in [('frozen',False),('online',True)]:
            name=f'{arm}_{seed}'
            heads[name],diagnostics[name]=fit(agg,features,base,examples,coords,seed,baseline_state,online,original)
            print(name,diagnostics[name],flush=True)
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in heads.items()})
    del features,base
    torch.cuda.empty_cache()
    with torch.inference_mode(),np.load(mining.OUT/'held_events.npz') as selected:
        held=torch.load(mining.OUT/'held_bank.pt',weights_only=True,mmap=True)
        g=held['gallery'].numpy()
        observed=mining.gallery_rows(model,predictor,heads,ds,labels,bank,g)
        torch.testing.assert_close(observed['base'],held['banks']['base'],rtol=.001,atol=3e-5)
        info,metrics=fixed.score_banks(g,selected['anchors'],bank['coords'][mining.images(g)].numpy(),observed)
        report=fixed.summarize(info,metrics,140,g,selected['anchors'])
    np.savez_compressed(OUT/'held.npz',**info,**metrics)
    s.write(OUT/'summary.json',dict(held=report,mining=diagnostics))
    print({k:v['hard'] for k,v in report.items()},flush=True)


if __name__=='__main__':
    main()
