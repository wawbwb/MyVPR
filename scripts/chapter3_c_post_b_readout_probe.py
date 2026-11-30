"""Compare global, regional and learned pooling directly at the B readout input."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_mid_layout as m

s,d,region=m.s,m.d,m.region
OUT=Path('logs/chapter3_c_post_b_readout_probe_v1')
WEIGHTS=(0.,.05,.15,.30)


@torch.inference_mode()
def collect(data):
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    head=region.predictor.load_head().cuda().eval()
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    rows=[]
    for i,(images,_,meta) in enumerate(d.loader(data['places'],ds,labels)):
        p=int(data['places'][i])
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*p:4*p+4],atol=0,rtol=0)
        layers=region.selected_features(model,images[0].cuda())
        last=layers[-1]
        _,_,raw=model.neck(layers)
        pred=head(region.predictor.regional_features(last)).squeeze(-1)
        w=region.predictor.multipliers(last[:,:1],raw.norm(dim=1,keepdim=True).cpu(),pred.cpu(),list(range(4*p,4*p+4)))[1]
        feat=(last+s.budget.allocate(last*(1-4e-6),raw,w.cuda())).contiguous()
        torch.testing.assert_close(model.readout(feat).cpu(),data['target'][4*i:4*i+4],rtol=.001,atol=3e-5)
        rows.append(F.adaptive_avg_pool2d(feat,2).cpu())
    return torch.cat(rows)


def learn(x,b,seed):
    torch.manual_seed(seed)
    head=nn.Sequential(nn.Conv2d(x.shape[1],64,1),nn.GELU(),nn.Flatten(),nn.Linear(256,128)).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    ids=torch.arange(len(b),device='cuda')
    scores=b@b.T
    neg=scores.masked_fill(ids[:,None]//4==ids[None,:]//4,-torch.inf).topk(8).indices
    for _ in range(256):
        q=torch.randint(len(b),(64,),device='cuda')
        p=q//4*4+(q%4+torch.randint(1,4,(64,),device='cuda'))%4
        n=neg[q,torch.randint(8,(64,),device='cuda')]
        u,v,t=F.normalize(head(x[torch.cat((q,p,n))])).chunk(3)
        margin=.95*(scores[q,p]-scores[q,n])+.05*(u*(v-t)).sum(1)
        loss=F.softplus(-margin/.05).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return head.eval()


@torch.no_grad()
def evaluate(x,b,heads):
    ab=b@b.T
    ids=torch.arange(len(x),device='cuda')
    same=ids[:,None]//4==ids[None,:]//4
    pos=ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device='cuda'))%4
    def hit(z):
        return z.gather(1,pos)>z.masked_fill(same,-torch.inf).amax(1,keepdim=True)
    orig=hit(ab)
    imp=ab.masked_fill(same,-torch.inf).argmax(1)
    features={'mean':x.mean((2,3)),'quadrants':F.normalize(x,dim=1).flatten(1)}
    features.update({name:h(x) for name,h in heads.items()})
    report,arrays={},dict(base=orig.cpu().numpy())
    for name,f in features.items():
        f=F.normalize(f)
        local=f@f.T
        pref=local.gather(1,pos)>local[ids,imp,None]
        r=dict(pair_rescue=int((pref&~orig).sum()),pair_harm=int((~pref&orig).sum()))
        for w in WEIGHTS:
            h=hit((1-w)*ab+w*local)
            fixed,lost=int((h&~orig).sum()),int((~h&orig).sum())
            r[str(w)]=[fixed,lost,fixed-lost]
            arrays[name+str(w)]=h.cpu().numpy()
        report[name]=r
    return report,arrays


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(m.OUT/'train.pt',weights_only=True)
    cache=OUT/'post_b.pt'
    if not cache.exists():
        s.readout.atomic_save(cache,collect(data))
    x=torch.load(cache,weights_only=True).cuda()
    b=F.normalize(data['target'].cuda())
    split=np.random.default_rng(301).permutation(len(data['places']))
    train,dev,held=[(v[:,None]*4+np.arange(4)).ravel() for v in (split[:200],split[200:390],split[390:])]
    heads={str(seed):learn(x[train],b[train],seed) for seed in m.SEEDS}
    dres,_=evaluate(x[dev],b[dev],heads)
    def best(names):
        return max(WEIGHTS,key=lambda w:sum(dres[n][str(w)][2] for n in names))
    selected={k:best([k]) for k in ('mean','quadrants')}
    selected['learned']=best(list(heads))
    result,arrays=evaluate(x[held],b[held],heads)
    np.testing.assert_array_equal(arrays['base'],np.load('logs/chapter3_c_local_rescue_probe_v1/held_hits.npz')['base'])
    np.savez_compressed(OUT/'held_hits.npz',**arrays)
    report=dict(selected=selected,dev=dres,held=result)
    s.write(OUT/'summary.json',report)
    s.readout.atomic_save(OUT/'weights.pt',{k:h.state_dict() for k,h in heads.items()})
    print(report,flush=True)


if __name__=='__main__':
    main()
