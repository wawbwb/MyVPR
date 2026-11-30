"""Train shared region attention with two valid references and several impostors."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_fixed_gallery_flip as fixed

c,s,region,d,mining=fixed.c,fixed.s,fixed.region,fixed.d,fixed.mining
OUT=Path('logs/chapter3_c_dual_reference_training_v1')
STEPS=480


def build_examples(base,coords,places,chosen):
    lookup={place:i for i,place in enumerate(places.tolist())}
    selected=np.asarray([lookup[int(p)] for p in chosen])
    samples=[]
    for views in fixed.PARTITIONS:
        other=np.setdiff1d(np.arange(4),views)
        q=(selected[:,None]*4+other).ravel()
        g=(np.arange(len(places))[:,None]*4+views).ravel()
        p=q[:,None]//4*4+views
        db=base[g]
        for start in range(0,len(q),64):
            part=slice(start,start+64)
            a,b=q[part],p[part]
            valid=fixed.distance_metres(coords[a],coords[g])>=25
            valid &= a[:,None]//4!=g[None,:]//4
            assert (valid.sum(1)>=8).all()
            score=base[a]@db.T
            neg=score.masked_fill(~torch.from_numpy(valid).cuda(),-torch.inf).topk(8).indices.cpu().numpy()
            samples.append(np.column_stack((a,b,g[neg])))
    return torch.as_tensor(np.concatenate(samples),device='cuda')


def fit(agg,features,index,base,examples,seed,dual):
    torch.manual_seed(seed)
    router=c.SharedRouter(features.shape[1],agg.boqs).cuda()
    opt=torch.optim.AdamW(router.parameters(),lr=.0007)
    q,p,neg=examples[:,0],examples[:,1:3],examples[:,3:]
    p_scores=(base[q,None]*base[p]).sum(2)
    n_scores=(base[q]*base[neg[:,0]]).sum(1)
    m0=p_scores.max(1).values-n_scores
    best=p_scores.argmax(1)
    correct=m0>0
    assert bool(correct.any()) and bool((~correct).any())
    prioritization=-m0.abs()/.04
    repair=prioritization.masked_fill(correct,-torch.inf).softmax(0)
    protect=prioritization.masked_fill(~correct,-torch.inf).softmax(0)
    rng=torch.Generator(device='cuda').manual_seed(seed+500)
    for step in range(STEPS):
        take=torch.cat((torch.multinomial(protect,2,True,generator=rng),torch.multinomial(repair,2,True,generator=rng)))
        extras=torch.rand((4,7),device='cuda',generator=rng).argsort(1)[:,:2]+1
        neg_rows=torch.cat((neg[take,:1],neg[take].gather(1,extras)),dim=1)
        rows=torch.cat((q[take,None],p[take],neg_rows),dim=1)
        z=c.read(agg,features[index[rows].cpu()].flatten(0,1).cuda().float(),router).reshape(4,6,-1)
        logits=(z[:,:1]*z[:,1:]).sum(2)
        pos, negatives=logits[:,:2],logits[:,2:]
        if dual:
            # Optimize the strongest available positive, with gradients for both views.
            positive=.02*(torch.logsumexp(pos/.02,dim=1)-math.log(2))
        else:
            positive=pos.gather(1,best[take,None]).flatten()
        strongest=negatives.max(1).values
        margin=positive-strongest
        rank=F.softplus(-margin[2:]/.025).mean()
        actual=pos.max(1).values-strongest
        guard=F.relu(m0[take[:2]].clamp(max=.02)-actual[:2]).mean()
        old_negative=(base[q[take],None]*base[neg_rows]).sum(2)
        inflation=F.relu(negatives[:2]-old_negative[:2]-.002).mean()
        loss=rank+25*guard+12*inflation+1.5*(z-base[rows]).square().sum(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(router.parameters(),1.)
        opt.step()
        if (step+1)%160==0:
            print('train',seed,'dual' if dual else 'single',step+1,'/',STEPS,flush=True)
    return router.eval()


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
    raw_rows=mining.images(places)
    base=archive['banks']['base'].cuda()
    with np.load(mining.OUT/'train_events.npz') as old,torch.no_grad():
        examples=build_examples(base,bank['coords'][raw_rows].numpy(),places,old['anchors'][:350])
    used=np.unique(examples.cpu().numpy())
    index=torch.full((len(base),),-1,dtype=torch.long,device='cuda')
    index[used]=torch.arange(len(used),device='cuda')
    position={int(r):j for j,r in enumerate(raw_rows[used])}
    wanted=np.unique(raw_rows[used]//4)
    print('training fixed-gallery cases',len(examples),'images',len(used),flush=True)
    features=None
    with torch.no_grad():
        for j,(place,(images,_,meta)) in enumerate(zip(wanted,d.loader(torch.from_numpy(wanted),ds,labels))):
            first=int(place)*4
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][first:first+4],rtol=0,atol=0)
            feat=c.prior.extract(model,predictor,images[0],list(range(first,first+4))).cpu().half()
            if features is None:
                features=torch.empty((len(used),*feat.shape[1:]),dtype=torch.float16)
            for k in range(4):
                if first+k in position:
                    features[position[first+k]]=feat[k]
            if (j+1)%300==0:
                print('training places encoded',j+1,'/',len(wanted),flush=True)
    heads={}
    for seed in mining.SEEDS:
        for arm,dual in [('single',False),('dual',True)]:
            heads[f'{arm}_{seed}']=fit(agg,features,index,base,examples,seed,dual)
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in heads.items()})
    del features,base,examples
    torch.cuda.empty_cache()
    with torch.inference_mode(), np.load(mining.OUT/'held_events.npz') as selection:
        held=torch.load(mining.OUT/'held_bank.pt',weights_only=True,mmap=True)
        g=held['gallery'].numpy()
        observed=mining.gallery_rows(model,predictor,heads,ds,labels,bank,g)
        torch.testing.assert_close(observed['base'],held['banks']['base'],rtol=.001,atol=3e-5)
        info,metrics=fixed.score_banks(g,selection['anchors'],bank['coords'][mining.images(g)].numpy(),observed)
        report=fixed.summarize(info,metrics,140,g,selection['anchors'])
        np.savez_compressed(OUT/'held.npz',**info,**metrics)
        s.write(OUT/'summary.json',report)
        print(report,flush=True)


if __name__=='__main__':
    main()
