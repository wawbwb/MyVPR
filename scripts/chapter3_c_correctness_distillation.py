"""Preserve the margins of A+B successes and existing C rescues during training."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_online_rank_protection as online

c,s,region,d,mining,fixed,dual=(online.c,online.s,online.region,online.d,online.mining,online.fixed,online.dual)
OUT=Path('logs/chapter3_c_correctness_distillation_v1')
LOCK=Path('logs/chapter3_abc_locked_322_v1')
STEPS=320


@torch.no_grad()
def mining_plan(agg,features,base,examples,coords,head):
    edited=torch.cat([c.read(agg,z.cuda().float(),head).cpu() for z in features.split(2)])
    edited_gpu=edited.cuda()
    new_negative=torch.cat([online.mine(edited_gpu,part,coords,views)[:,0].cpu()
                           for part,views in zip(examples.chunk(6),fixed.PARTITIONS)])
    del edited_gpu
    e=examples.cpu()
    query,positive,old_negative=e[:,0],e[:,1:3],e[:,3]
    def margin(z,negative):
        output=[]
        for start in range(0,len(query),64):
            ix=slice(start,start+64)
            q=z[query[ix]]
            p=z[positive[ix]]
            n=z[negative[ix]]
            output.append(((q[:,None]*p).sum(2).max(1).values-(q*n).sum(1)))
        return torch.cat(output)
    margin_ab=margin(base,old_negative)
    margin_c=margin(edited,new_negative)
    third=torch.where((new_negative==old_negative)|(new_negative!=e[:,4]),e[:,4],e[:,5])
    rows=torch.column_stack((query,positive,old_negative,new_negative,third))
    rows[:,4]=torch.where(new_negative==old_negative,e[:,5],rows[:,4])
    return rows.cuda(),margin_ab.cuda(),margin_c.cuda()


def train(agg,features,base,initial,triplets,ab_margin,c_margin,seed,oracle):
    router=c.SharedRouter(features.shape[1],agg.boqs).cuda()
    router.load_state_dict(initial)
    optimizer=torch.optim.AdamW(router.parameters(),lr=.00018)
    safe=ab_margin>0
    rescued=(~safe)&(c_margin>0)
    unresolved=(~safe)&(~rescued)
    assert all(bool(group.any()) for group in (safe,rescued,unresolved))
    probability=[(-ab_margin.abs()/.045).masked_fill(~g,-torch.inf).softmax(0)
                 for g in (safe,rescued,unresolved)]
    rng=torch.Generator(device='cuda').manual_seed(3090+seed)
    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        for group,weights in enumerate(probability):
            i=torch.multinomial(weights,1,replacement=True,generator=rng)
            rows=triplets[i].flatten().cpu()
            value=c.read(agg,features[rows].cuda().float(),router)
            similarities=(value[0]*value[1:]).sum(1)
            margin=similarities[:2].max()-similarities[2:].max()
            target=(ab_margin[i] if group==0 else c_margin[i]).clamp(0,.025)
            if group==0 or (group==1 and oracle):
                ranking=40*F.relu(target-margin).mean()
            else:
                ranking=F.softplus(-margin/.025)
            anchor=2*(value-base[rows].cuda()).square().sum(1).mean()
            ((ranking+anchor)/3).backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(),1.)
        optimizer.step()
        if (step+1)%160==0:
            print(seed,'correctness' if oracle else 'control',step+1,'/',STEPS,flush=True)
    return router.eval()


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2200*1024**2
    torch.cuda.set_per_process_memory_fraction(.06)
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
    base=archive['banks']['base']
    coords=bank['coords'][mining.images(places)].numpy()
    with np.load(mining.OUT/'train_events.npz') as selected,torch.no_grad():
        examples=dual.build_examples(base.cuda(),coords,places,selected['anchors'][:350])
    features=None
    with torch.no_grad():
        for j,(place,(images,_,meta)) in enumerate(zip(places,d.loader(torch.from_numpy(places),ds,labels))):
            idx=int(place)*4
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][idx:idx+4],rtol=0,atol=0)
            for k,pixels in enumerate(images[0].split(2)):
                assert pixels.shape[-2:]==(280,280)
                z=c.prior.extract(model,predictor,pixels,list(range(idx+2*k,idx+2*k+len(pixels))))
                if features is None:
                    features=torch.empty((len(base),*z.shape[1:]),dtype=torch.float16)
                first=4*j+2*k
                features[first:first+len(z)]=z.cpu().half()
            if (j+1)%300==0:
                print('train features',j+1,'/',len(places),flush=True)
    original=torch.load(LOCK/'model/c_continued.pt',weights_only=True,map_location='cpu')
    heads,diagnostics={},{}
    for seed in mining.SEEDS:
        state=original[f'clean_{seed}']
        initial=c.SharedRouter(features.shape[1],agg.boqs).cuda().eval()
        initial.load_state_dict(state)
        triplets,ab_margin,c_margin=mining_plan(agg,features,base,examples,coords,initial)
        diagnostics[str(seed)]={'ab_correct':int((ab_margin>0).sum()),
                                'c_rescued':int(((ab_margin<=0)&(c_margin>0)).sum()),
                                'c_lost':int(((ab_margin>0)&(c_margin<=0)).sum())}
        print('training cases',seed,diagnostics[str(seed)],flush=True)
        for key,oracle in [('control',False),('correctness',True)]:
            heads[f'{key}_{seed}']=train(agg,features,base,state,triplets,ab_margin,c_margin,seed,oracle)
    s.readout.atomic_save(OUT/'weights.pt',{k:v.state_dict() for k,v in heads.items()})
    s.write(OUT/'training_summary.json',diagnostics)


if __name__=='__main__':
    main()
