"""Calibrate two frozen-router scales using true flips or matched near misses."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_dense_flip_mining as mining

c,s,region,d=mining.c,mining.s,mining.region,mining.d
OUT=Path('logs/chapter3_c_flip_replay_v1')


def paired_rows(base,edited,coords,anchors,event_rows):
    positive=mining.positive_indices(anchors)
    first_neg,first_score=mining.negatives(base,coords,anchors)
    final_neg,final_score=mining.negatives(edited,coords,anchors)
    before=(base[anchors,None]*base[positive]).sum(2).cpu().numpy()-first_score[:,None]
    after=(edited[anchors,None]*edited[positive]).sum(2).cpu().numpy()-final_score[:,None]
    a,b=np.nonzero((before>0)&(after<=0))
    flips=np.column_stack((anchors[a],positive[a,b],final_neg[a]))
    np.testing.assert_array_equal(flips,event_rows)
    # Match controls without replacement by the baseline positive/negative margin.
    ca,cb=np.nonzero((before>0)&(after>0))
    available=np.ones(len(ca),dtype=bool)
    controls=[]
    for margin in before[a,b]:
        j=np.where(available,np.abs(before[ca,cb]-margin),np.inf).argmin()
        assert available[j]
        available[j]=False
        controls.append((anchors[ca[j]],positive[ca[j],cb[j]],final_neg[ca[j]]))
    ra,rb=np.nonzero((before<=0)&(after>0))
    preserve=np.column_stack((anchors[ra],positive[ra,rb],final_neg[ra]))
    assert len(preserve)>0 and len(flips)>0
    return dict(flip=flips,matched=np.asarray(controls),preserve=preserve)


def calibrate(agg,router,features,table,base,original,guards,rescues):
    model=copy.deepcopy(router).requires_grad_(False)
    model.scale.requires_grad_(True)
    initial=model.scale.detach().clone()
    opt=torch.optim.AdamW([model.scale],lr=.003,weight_decay=0)
    guards=torch.from_numpy(guards).cuda()
    rescues=torch.from_numpy(rescues).cuda()
    rng=torch.Generator(device='cuda').manual_seed(125)
    for _ in range(96):
        guard=guards[torch.randint(len(guards),(2,),device='cuda',generator=rng)]
        keep=rescues[torch.randint(len(rescues),(2,),device='cuda',generator=rng)]
        rows=torch.cat((guard,keep))
        z=c.read(agg,features[table[rows].cpu()].flatten(0,1).cuda().float(),model).reshape(4,3,-1)
        left,pos,neg=z.unbind(1)
        margin=(left*(pos-neg)).sum(1)
        qa,pa,na=rows.T
        first=(base[qa]*(base[pa]-base[na])).sum(1)
        previous=(original[qa]*(original[pa]-original[na])).sum(1)
        protection=F.relu(first[:2].clamp(min=0,max=.015)-margin[:2]).mean()
        preservation=F.relu(previous[2:].clamp(min=0,max=.015)-margin[2:]).mean()
        loss=protection+preservation+.005*(model.scale-initial).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>5000*1024**2
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    args=s.rules.settings(True)
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ix in zip(schedule,bank['batches']) for r,l in zip(ix[::4],batch)}
    dataset=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    predictor=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    state=torch.load(c.OUT/'weights.pt',weights_only=True,map_location='cpu')
    train=torch.load(mining.OUT/'train_bank.pt',weights_only=True,mmap=True)
    gallery=train['gallery'].numpy()
    rows=mining.images(gallery)
    row_index={int(r):i for i,r in enumerate(rows)}
    where={place:i for i,place in enumerate(gallery.tolist())}
    base=train['banks']['base'].cuda()
    sets={}
    heads={}
    with np.load(mining.OUT/'train_events.npz') as archived, torch.no_grad():
        anchors=mining.images(np.asarray([where[int(p)] for p in archived['anchors']]))
        for seed in mining.SEEDS:
            key=f'shared_{seed}'
            event=archived[key]
            local=np.asarray([[row_index[int(r)] for r in trip] for trip in event])
            edited=train['banks'][key].cuda()
            sets[key]=paired_rows(base,edited,bank['coords'][rows].numpy(),anchors,local)
            router=c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
            router.load_state_dict(state[key])
            heads[key]=router
    selected=np.unique(np.concatenate([a.flatten() for triplets in sets.values() for a in triplets.values()]))
    table=torch.full((len(rows),),-1,dtype=torch.long,device='cuda')
    table[selected]=torch.arange(len(selected),device='cuda')
    by_row={int(r):i for i,r in enumerate(rows[selected])}
    cached=[None]*len(selected)
    places=np.unique(rows[selected]//4)
    with torch.no_grad():
        for place,(images,_,meta) in zip(places,d.loader(torch.from_numpy(places),dataset,labels)):
            i=int(place)*4
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][i:i+4],rtol=0,atol=0)
            features=c.prior.extract(model,predictor,images[0],list(range(i,i+4)))
            for j in range(4):
                if i+j in by_row:
                    cached[by_row[i+j]]=features[j].cpu().half()
    features=torch.stack(cached)
    del cached
    adaptations={}
    diagnostics={}
    for seed in mining.SEEDS:
        name=f'shared_{seed}'
        original=train['banks'][name].cuda()
        for arm in ('flip','matched'):
            key=f'{arm}_{seed}'
            adaptations[key]=calibrate(agg,heads[name],features,table,base,original,sets[name][arm],sets[name]['preserve'])
            diagnostics[key]=dict(guard_count=len(sets[name][arm]),rescue_count=len(sets[name]['preserve']),
                                  init=heads[name].scale.detach().cpu().tolist(),
                                  final=adaptations[key].scale.detach().cpu().tolist())
            print(key,diagnostics[key],flush=True)
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in adaptations.items()})
    del features,base,original,edited
    torch.cuda.empty_cache()
    held=torch.load(mining.OUT/'held_bank.pt',weights_only=True,mmap=True)
    places=held['gallery'].numpy()
    with np.load(mining.OUT/'held_events.npz') as events:
        chosen=events['anchors']
    with torch.inference_mode():
        observed=mining.gallery_rows(model,predictor,adaptations,dataset,labels,bank,places)
        torch.testing.assert_close(observed['base'],held['banks']['base'],rtol=.001,atol=3e-5)
        combined={'base':observed.pop('base'),**{k:v for k,v in held['banks'].items() if k!='base'},**observed}
        report,events=mining.assess(combined,places,chosen,bank['coords'][mining.images(places)].numpy(),140)
    np.savez_compressed(OUT/'events.npz',**events)
    s.write(OUT/'summary.json',dict(calibration=diagnostics,held=report))
    print(report,flush=True)


if __name__=='__main__':
    main()
