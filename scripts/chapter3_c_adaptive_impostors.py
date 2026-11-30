"""Test online impostor mining with a matched static-mining control."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_query_region_ranking as previous

s,d,region=previous.s,previous.d,previous.region
OUT=Path('logs/chapter3_c_adaptive_impostors_v1')
SEEDS=(42,43,44)
STEPS=160
REFRESH=40


@torch.no_grad()
def encode(aggregator, features, head):
    return torch.cat([previous.read(aggregator,x.cuda().float(),head) for x in features.split(8)])


@torch.no_grad()
def mine(base, edited, q, p, different, baseline_impostor, adaptive):
    score=edited@edited.T
    strongest=score.masked_fill(~different,-torch.inf).argmax(1)
    chosen=strongest if adaptive else baseline_impostor
    n=chosen[q]
    base_margin=base[q,p]-base[q,n]
    after=score[q,p]-score[q,n]
    # Distinguish original successes using the strongest baseline impostor.
    originally_correct=base[q,p]>base[q,baseline_impostor[q]]
    flipped=originally_correct&(after<=0)
    priority=torch.where(originally_correct,2*flipped.float(),0.)
    distance=after.abs() if adaptive else base_margin.abs()
    log_weights=priority-distance/.04
    protect=log_weights.masked_fill(~originally_correct,-torch.inf).softmax(0)
    repair=log_weights.masked_fill(originally_correct,-torch.inf).softmax(0)
    return n,protect,repair,int(flipped.sum()),int((strongest!=baseline_impostor).sum())


def fit(agg,features,z,seed,adaptive):
    torch.manual_seed(seed)
    head=previous.SharedRouter(features.shape[1],agg.boqs).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    ids=torch.arange(len(z),device='cuda')
    different=ids[:,None]//4!=ids[None,:]//4
    base=z@z.T
    baseline_impostor=base.masked_fill(~different,-torch.inf).argmax(1)
    q=ids.repeat_interleave(3)
    p=(ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device='cuda'))%4).flatten()
    assert (base[q,p]<=base[q,baseline_impostor[q]]).any()
    logs=[]
    for step in range(STEPS):
        if step%REFRESH==0:
            # Static and adaptive training inspect the same galleries for diagnostics.
            gallery=z if step==0 else encode(agg,features,head)
            n,protect,repair,flipped,switches=mine(base,gallery if adaptive else z,q,p,different,
                                                  baseline_impostor,adaptive)
            if not adaptive and step:
                _,_,_,flipped,switches=mine(base,gallery,q,p,different,baseline_impostor,True)
            logs.append(dict(step=step,flipped=flipped,impostor_switches=switches))
        safe=torch.multinomial(protect,2,replacement=True)
        hard=torch.multinomial(repair,2,replacement=True)
        t=torch.cat((safe,hard))
        rows=torch.cat((q[t],p[t],n[t]))
        v=previous.read(agg,features[rows.cpu()].cuda().float(),head)
        a,b,c=v.chunk(3)
        negative=(a*c).sum(1)
        margin=(a*b).sum(1)-negative
        base_margin=base[q[t],p[t]]-base[q[t],n[t]]
        guard=F.relu(base_margin[:2].clamp(max=.02)-margin[:2]).mean()
        boost=F.relu(negative[:2]-base[q[safe],n[safe]]-.001).mean()
        loss=(F.softplus(-margin[2:]/.025).mean()+30*guard+20*boost
              +2*(v-z[rows]).square().sum(1).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.)
        opt.step()
    return head.eval(),logs


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>5000*1024**2
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(previous.prior.prior.m.OUT/'train.pt',weights_only=True)
    split=np.random.default_rng(301).permutation(len(data['places']))
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    head=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)

    def extract(subset):
        places=data['places'][subset]
        rows=(subset[:,None]*4+np.arange(4)).ravel()
        base=data['target'][rows]
        for i,(place,(images,_,meta)) in enumerate(zip(places,d.loader(places,ds,labels))):
            idx=int(place)*4
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][idx:idx+4],rtol=0,atol=0)
            feat=previous.prior.extract(model,head,images[0],list(range(idx,idx+4)))
            torch.testing.assert_close(model.readout(feat).cpu(),base[4*i:4*i+4],rtol=.001,atol=3e-5)
            yield feat,base[4*i:4*i+4]

    with torch.no_grad():
        batches=list((feat.cpu().half(),z) for feat,z in extract(split[:200]))
    x=torch.cat([v for v,_ in batches])
    z=torch.cat([v for _,v in batches]).cuda()
    del batches
    heads,diagnostics={},{}
    for mode,adaptive in [('static',False),('adaptive',True)]:
        for seed in SEEDS:
            key=f'{mode}_{seed}'
            heads[key],diagnostics[key]=fit(agg,x,z,seed,adaptive)
            print(key,diagnostics[key],flush=True)
    s.readout.atomic_save(OUT/'weights.pt',{k:v.state_dict() for k,v in heads.items()})
    del x,z
    torch.cuda.empty_cache()
    chunks={name:[] for name in ('base',*heads)}
    with torch.no_grad():
        for feat,z in extract(split[390:]):
            chunks['base'].append(z)
            for key,h in heads.items():
                chunks[key].append(previous.read(agg,feat,h).cpu())
        ranks={k:previous.ranks(torch.cat(v).cuda()) for k,v in chunks.items()}
    base=ranks['base']
    with np.load(previous.OUT/'ranks.npz') as old:
        for i,value in enumerate(base):
            np.testing.assert_array_equal(value,old[f'base_{i}'])
        for seed in SEEDS:
            ranks[f'previous_{seed}']=(old[f'shared_{seed}_0'],old[f'shared_{seed}_1'])
    report={k:dict(any_view=previous.compare(base[0],v[0]),fixed_view=previous.compare(base[1],v[1]))
            for k,v in ranks.items()}
    np.savez_compressed(OUT/'ranks.npz',**{f'{k}_{i}':a for k,v in ranks.items() for i,a in enumerate(v)})
    s.write(OUT/'summary.json',dict(retrieval=report,mining=diagnostics))
    print(report,flush=True)


if __name__=='__main__':
    main()
