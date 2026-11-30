"""Train a single-image BoQ attention prior from hard-pair occlusion responses."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_post_b_readout_probe as prior

s,d,region=prior.s,prior.d,prior.region
OUT=Path('logs/chapter3_c_occlusion_attention_v1')
GRID=4


class AttentionPrior(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.score=nn.Sequential(nn.Conv2d(channels,32,1),nn.GELU(),
                                 nn.Conv2d(32,32,3,padding=1,groups=32),nn.GELU(),
                                 nn.Conv2d(32,1,1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self,pooled):
        scores=self.score(pooled).tanh().flatten(1)
        return .5*(scores-scores.amax(1,keepdim=True))


def aggregate(agg,feat,bias):
    masks=F.interpolate(bias.reshape(-1,1,GRID,GRID),size=feat.shape[-2:],mode='nearest').flatten(1)
    tokens=agg.norm_input(agg.proj_c(feat.contiguous()).flatten(2).transpose(1,2))
    results=[]
    for block in agg.boqs:
        tokens=block.encoder(tokens)
        query=block.queries.repeat(len(feat),1,1)
        query=block.norm_q(query+block.self_attn(query,query,query)[0])
        output=block.cross_attn(query,tokens,tokens,key_padding_mask=masks)[0]
        results.append(block.norm_out(output))
    return F.normalize(agg.fc(torch.cat(results,dim=1).transpose(1,2)).flatten(1))


def extract(model,head,images,ids):
    layers=region.selected_features(model,images.cuda())
    last=layers[-1]
    _,_,raw=model.neck(layers)
    prediction=head(region.predictor.regional_features(last)).squeeze(-1)
    weights=region.predictor.multipliers(last[:,:1],raw.norm(dim=1,keepdim=True).cpu(),
                                         prediction.cpu(),ids)[1]
    return (last+s.budget.allocate(last*(1-4e-6),raw,weights.cuda())).contiguous()


def triplets(x,fixed_view):
    ids=torch.arange(len(x),device=x.device)
    same=ids[:,None]//4==ids[None,:]//4
    scores=x@x.T
    negative=scores.masked_fill(same,-torch.inf).argmax(1)
    positive=scores.masked_fill(~same,-torch.inf)
    positive.fill_diagonal_(-torch.inf)
    if fixed_view:
        views=ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device=x.device))%4
        margins=scores.gather(1,views)-scores[ids,negative,None]
        # The closest wrong view, or the closest correct view if none are wrong.
        costs=margins.abs()+2*(margins>0)
        positive=views.gather(1,costs.argmin(1,keepdim=True)).flatten()
    else:
        positive=positive.argmax(1)
    margin=scores[ids,positive]-scores[ids,negative]
    return positive,negative,margin


def collect_teacher(model,head,agg,base,train,loader,fixed_view):
    indices=(train[:,None]*4+np.arange(4)).ravel()
    bank=base[indices].cuda()
    pos,neg,margin=triplets(bank,fixed_view)
    errors=(margin<=0).cpu().numpy()
    correct=np.flatnonzero(~errors)
    order=correct[np.argsort(margin[correct].cpu().numpy())]
    chosen=np.flatnonzero(errors).tolist()+order[:max(128,int(errors.sum()))].tolist()
    take=set(chosen)
    occlusion=-8*torch.eye(GRID**2,device='cuda')
    xs,labels,guard=[],[],[]
    for i,(place,images) in enumerate(loader(train)):
        selected=[j for j in range(4) if 4*i+j in take]
        if not selected:
            continue
        feat=extract(model,head,images,list(range(4*place,4*place+4)))
        torch.testing.assert_close(model.readout(feat),bank[4*i:4*i+4],rtol=.001,atol=3e-5)
        if not xs:
            zero=feat.new_zeros(len(feat),GRID**2)
            torch.testing.assert_close(aggregate(agg,feat,zero),model.readout(feat),rtol=.001,atol=3e-5)
        for j in selected:
            row=4*i+j
            feature=feat[j:j+1]
            masked=torch.cat([aggregate(agg,feature.expand(len(t),-1,-1,-1),t) for t in occlusion.split(4)])
            drop=margin[row]-masked@(bank[pos[row]]-bank[neg[row]])
            xs.append(F.adaptive_avg_pool2d(feature,GRID).cpu())
            labels.append(drop.cpu())
            guard.append(bool(margin[row]>0))
    return torch.cat(xs),torch.stack(labels),torch.tensor(guard)


def fit(x,delta,guard,seed,shuffled):
    torch.manual_seed(seed)
    net=AttentionPrior(x.shape[1]).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    target=(delta/.02).softmax(1)
    if shuffled:
        rng=torch.Generator(device='cuda').manual_seed(733)
        order=torch.rand(target.shape,device='cuda',generator=rng).argsort(1)
        target=target.gather(1,order)
    for _ in range(256):
        ids=torch.randint(len(x),(32,),device='cuda')
        bias=net(x[ids])
        loss=F.kl_div(bias.log_softmax(1),target[ids],reduction='batchmean')
        loss=loss+.1*(bias.square().mean(1)*guard[ids]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net.eval()


def ranks(z):
    ids=torch.arange(len(z),device=z.device)
    same=ids[:,None]//4==ids[None,:]//4
    sim=z@z.T
    positive=sim.masked_fill(~same,-torch.inf)
    positive.fill_diagonal_(-torch.inf)
    return ((sim>positive.amax(1,keepdim=True))&~same).sum(1)+1


def score(held,loader,base,model,head,agg,heads):
    chunks={k:[] for k in heads}
    rows=(held[:,None]*4+np.arange(4)).ravel()
    archive=base[rows]
    for i,(place,images) in enumerate(loader(held)):
        feat=extract(model,head,images,list(range(4*place,4*place+4)))
        torch.testing.assert_close(model.readout(feat).cpu(),archive[4*i:4*i+4],rtol=.001,atol=3e-5)
        pooled=F.adaptive_avg_pool2d(feat,GRID)
        for name,h in heads.items():
            chunks[name].append(aggregate(agg,feat,h(pooled)).cpu())
        if (i+1)%40==0:
            print('held places encoded',i+1,'/',len(held),flush=True)
    orig=ranks(archive.cuda())
    result={k:ranks(torch.cat(v).cuda()).cpu().numpy() for k,v in chunks.items()}
    result['base']=orig.cpu().numpy()
    return result


def main():
    global OUT
    fixed_view=sys.argv[1:]==['--fixed-view']
    if fixed_view:
        OUT=OUT.with_name('chapter3_c_occlusion_attention_fixed_view_v1')
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3600*1024**2
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(prior.m.OUT/'train.pt',weights_only=True)
    split=np.random.default_rng(301).permutation(len(data['places']))
    train,held=split[:200],split[390:]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    head=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    dataset=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    def loader(subset):
        places=data['places'][subset]
        for place,(images,_,meta) in zip(places,d.loader(places,dataset,labels)):
            idx=int(place)*4
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][idx:idx+4],rtol=0,atol=0)
            yield int(place),images[0]
    cache=OUT/'teacher.pt'
    if not cache.exists():
        with torch.no_grad():
            x,delta,guard=collect_teacher(model,head,agg,data['target'],train,loader,fixed_view)
        s.readout.atomic_save(cache,dict(x=x,delta=delta,guard=guard))
    cache_data=torch.load(cache,weights_only=True)
    x,delta,guard=(cache_data[k].cuda() for k in ('x','delta','guard'))
    print('teacher pairs',len(x),'originally wrong',int((~guard).sum()),flush=True)
    heads={f'{arm}_{seed}':fit(x,delta,guard,seed,shuffle)
           for arm,shuffle in [('aligned',False),('shuffled',True)] for seed in (42,43,44)}
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in heads.items()})
    with torch.inference_mode():
        result=score(held,loader,data['target'],model,head,agg,heads)
    original=result['base']
    report={k:dict(r1=int((v==1).sum()),r10=int((v<=10).sum()),fixed=int(((v==1)&(original>1)).sum()),
                   lost=int(((v>1)&(original==1)).sum()),rank2_fixed=int(((v==1)&(original==2)).sum()))
            for k,v in result.items()}
    np.savez_compressed(OUT/'held_ranks.npz',**result)
    s.write(OUT/'summary.json',dict(train_places=len(train),held_places=len(held),queries=len(original),
                                   teacher_pairs=len(x),teacher_errors=int((~guard).sum()),results=report))
    print(report,flush=True)


if __name__=='__main__':
    main()
