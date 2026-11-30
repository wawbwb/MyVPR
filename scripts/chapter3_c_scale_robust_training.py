"""Test scale jitter during training of a single-readout BoQ region router."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_online_rank_protection as online

c,s,region,d,mining,fixed,dual=(online.c,online.s,online.region,online.d,online.mining,online.fixed,online.dual)
OUT=Path('logs/chapter3_c_scale_robust_training_v1')
STEPS=240


def jitter(images,place):
    size=torch.tensor([.90,.93,.96,.99],device=images.device).roll(place%4)
    affine=torch.zeros((len(images),2,3),device=images.device,dtype=images.dtype)
    affine[:,0,0]=affine[:,1,1]=size
    affine[:,0,2]=.5*(1-size)*(1 if place%2 else -1)
    affine[:,1,2]=.5*(1-size)*(1 if place%3 else -1)
    grid=F.affine_grid(affine,images.shape,align_corners=False)
    return F.grid_sample(images,grid,mode='bilinear',align_corners=False)


def fit(agg,features,descriptors,baseline,examples,state,seed,use_jitter):
    torch.manual_seed(seed)
    head=c.SharedRouter(features[0].shape[1],agg.boqs).cuda()
    head.load_state_dict(state)
    opt=torch.optim.AdamW(head.parameters(),lr=.00025)
    q,p,n=examples[:,0],examples[:,1:3],examples[:,3:]
    source=(baseline[q,None]*baseline[p]).sum(2).max(1).values-(baseline[q]*baseline[n[:,0]]).sum(1)
    priority=-source.abs()/.04
    safe=priority.masked_fill(source<=0,-torch.inf).softmax(0)
    hard=priority.masked_fill(source>0,-torch.inf).softmax(0)
    rng=torch.Generator(device='cuda').manual_seed(608+seed)
    for step in range(STEPS):
        aug=int(use_jitter and step%2==1)
        base=descriptors[aug]
        take=torch.cat((torch.multinomial(safe,2,True,generator=rng),torch.multinomial(hard,2,True,generator=rng)))
        # Select the three hardest negatives as scored by this particular training view.
        pool=n[take]
        ranking=(base[q[take],None]*base[pool]).sum(2).topk(3).indices
        neg=pool.gather(1,ranking)
        rows=torch.cat((q[take,None],p[take],neg),dim=1)
        z=c.read(agg,features[aug][rows.cpu()].flatten(0,1).cuda().float(),head).reshape(4,6,-1)
        scores=(z[:,:1]*z[:,1:]).sum(2)
        sp,sn=scores[:,:2],scores[:,2:]
        prior=(base[rows[:,:1]]*base[rows[:,1:]]).sum(2)
        m0=prior[:,:2].max(1).values-prior[:,2:].max(1).values
        margin=sp.max(1).values-sn.max(1).values
        keep=F.relu(m0.clamp(min=0,max=.02)-margin)*(m0>0)
        inflate=F.relu((sn-prior[:,2:]).amax(1)-.001)*(m0>0)
        loss=(F.softplus(-margin[2:]/.025).mean()+35*keep.mean()+20*inflate.mean()
              +2*(z-base[rows]).square().sum(2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.)
        opt.step()
        if (step+1)%120==0:
            print(seed,'jitter' if use_jitter else 'clean',step+1,'/',STEPS,flush=True)
    return head.eval()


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
    archive=torch.load(mining.OUT/'train_bank.pt',weights_only=True,mmap=True)
    places=archive['gallery'].numpy()
    rows=mining.images(places)
    base=archive['banks']['base'].cuda()
    with np.load(mining.OUT/'train_events.npz') as selected,torch.no_grad():
        examples=dual.build_examples(base,bank['coords'][rows].numpy(),places,selected['anchors'][:350])
    features=None
    jittered=[]
    with torch.no_grad():
        for i,(place,(images,_,meta)) in enumerate(zip(places,d.loader(torch.from_numpy(places),ds,labels))):
            start=int(place)*4
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][start:start+4],rtol=0,atol=0)
            pixels=images[0].cuda()
            assert pixels.shape[-2:]==(280,280)
            ix=list(range(start,start+4))
            clean=c.prior.extract(model,predictor,pixels,ix)
            shifted=c.prior.extract(model,predictor,jitter(pixels,int(place)),ix)
            if features is None:
                features=[torch.empty((len(base),*clean.shape[1:]),dtype=torch.float16) for _ in range(2)]
            for cache,v in zip(features,(clean,shifted)):
                cache[4*i:4*i+4]=v.cpu().half()
            jittered.append(model.readout(shifted).cpu())
            if (i+1)%300==0:
                torch.testing.assert_close(model.readout(clean),base[4*i:4*i+4],rtol=.001,atol=3e-5)
                print('paired 280 training places',i+1,'/',len(places),flush=True)
    descriptors=(base,torch.cat(jittered).cuda())
    del jittered
    source=torch.load(online.OUT/'weights.pt',weights_only=True,map_location='cpu')
    heads={}
    for seed in mining.SEEDS:
        for arm,aug in [('clean',False),('jitter',True)]:
            heads[f'{arm}_{seed}']=fit(agg,features,descriptors,base,examples,source[f'online_{seed}'],seed,aug)
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in heads.items()})
    del features,descriptors,base
    torch.cuda.empty_cache()
    with torch.inference_mode(),np.load(mining.OUT/'held_events.npz') as selected:
        held=torch.load(mining.OUT/'held_bank.pt',weights_only=True,mmap=True)
        g=held['gallery'].numpy()
        observed=mining.gallery_rows(model,predictor,heads,ds,labels,bank,g)
        torch.testing.assert_close(observed['base'],held['banks']['base'],rtol=.001,atol=3e-5)
        info,metrics=fixed.score_banks(g,selected['anchors'],bank['coords'][mining.images(g)].numpy(),observed)
        report=fixed.summarize(info,metrics,140,g,selected['anchors'])
    np.savez_compressed(OUT/'held.npz',**info,**metrics)
    s.write(OUT/'summary.json',dict(train_size=280,held=report))
    print({k:v['hard'] for k,v in report.items()},flush=True)


if __name__=='__main__':
    main()
