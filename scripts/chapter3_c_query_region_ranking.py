"""Query-conditioned regional attention trained on A+B rank ambiguities."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_occlusion_attention as prior

s,d,region=prior.s,prior.d,prior.region
OUT=Path('logs/chapter3_c_query_region_ranking_v1')


class RegionRouter(nn.Module):
    def __init__(self,channels,blocks):
        super().__init__()
        width=64
        self.project=nn.Conv2d(channels,width,1)
        self.local=nn.Conv2d(width,width,3,padding=1,groups=width)
        self.context=nn.TransformerEncoderLayer(width,4,128,dropout=0,batch_first=True,norm_first=True)
        self.query=nn.ModuleList([nn.Linear(b.queries.shape[-1],width,bias=False) for b in blocks])
        self.key=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in blocks])
        self.scale=nn.Parameter(torch.zeros(len(blocks)))

    def regions(self,x):
        x=self.project(F.adaptive_avg_pool2d(x,4))
        return self.context((x+F.gelu(self.local(x))).flatten(2).transpose(1,2))

    def bias(self,regions,query,block,size):
        q=F.normalize(self.query[block](query),dim=-1)
        k=F.normalize(self.key[block](regions),dim=-1)
        mask=self.scale[block].tanh()*(q@k.transpose(1,2))
        return F.interpolate(mask.unflatten(2,(4,4)),size=size,mode='nearest').flatten(2)


class SharedRouter(RegionRouter):
    def bias(self,regions,query,block,size):
        q=F.normalize(self.query[block](query),dim=-1).mean(1,keepdim=True)
        k=F.normalize(self.key[block](regions),dim=-1)
        mask=self.scale[block].tanh()*(q@k.transpose(1,2))
        return F.interpolate(mask.unflatten(2,(4,4)),size=size,mode='nearest').flatten(2).expand(-1,query.size(1),-1)


def read(agg,feature,router):
    x=agg.norm_input(agg.proj_c(feature).flatten(2).transpose(1,2))
    regions=router.regions(feature)
    output=[]
    for i,block in enumerate(agg.boqs):
        x=block.encoder(x)
        q=block.queries.repeat(len(x),1,1)
        q=block.norm_q(q+block.self_attn(q,q,q)[0])
        b=router.bias(regions,q,i,feature.shape[-2:])
        mask=b[:,None].expand(-1,block.cross_attn.num_heads,-1,-1).flatten(0,1)
        value=block.cross_attn(q,x,x,attn_mask=mask)[0]
        output.append(block.norm_out(value))
    return F.normalize(agg.fc(torch.cat(output,1).transpose(1,2)).flatten(1))


def train(agg,features,base,seed,kind):
    torch.manual_seed(seed)
    net=kind(features.shape[1],agg.boqs).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    ids=torch.arange(len(base),device='cuda')
    sim=base@base.T
    same=ids[:,None]//4==ids[None,:]//4
    n=sim.masked_fill(same,-torch.inf).argmax(1).repeat_interleave(3)
    p=(ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device='cuda'))%4).flatten()
    q=ids.repeat_interleave(3)
    diff=sim[q,p]-sim[q,n]
    probabilities=(-diff.abs()/.04).softmax(0)
    with torch.no_grad():
        sample=features[:2].cuda().float()
        torch.testing.assert_close(read(agg,sample,net),base[:2],rtol=.004,atol=.00015)
    for _ in range(160):
        take=torch.multinomial(probabilities,4,replacement=True)
        flat=torch.cat((q[take],p[take],n[take]))
        v=read(agg,features[flat.cpu()].cuda().float(),net)
        a,b,c=v.chunk(3)
        new=(a*(b-c)).sum(1)
        old=diff[take]
        keep=(old>0)*F.relu(old.clamp(max=.02)-new)
        loss=F.softplus(-new/.025).mean()+20*keep.mean()+2*(v-base[flat]).square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    return net.eval()


@torch.no_grad()
def ranks(z):
    ids=torch.arange(len(z),device=z.device)
    score=z@z.T
    same=ids[:,None]//4==ids[None,:]//4
    positive=ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device=z.device))%4
    negatives=score.masked_fill(same,-torch.inf).sort(1,descending=True).values
    positive_scores=score.gather(1,positive)
    fixed=torch.searchsorted(-negatives.contiguous(),-positive_scores.contiguous(),right=True)+1
    return fixed.min(1).values.cpu().numpy(),fixed.cpu().numpy()


def compare(before,after):
    fixed=(before>1)&(after==1)
    lost=(before==1)&(after>1)
    return dict(r1=int((after==1).sum()),r10=int((after<=10).sum()),fixed=int(fixed.sum()),
                lost=int(lost.sum()),rank2_fixed=int(((before==2)&fixed).sum()))


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>5000*1024**2
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(prior.prior.m.OUT/'train.pt',weights_only=True)
    split=np.random.default_rng(301).permutation(len(data['places']))
    train_places,held_places=split[:200],split[390:]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    head=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    @torch.no_grad()
    def features(subset):
        places=data['places'][subset]
        rows=(subset[:,None]*4+np.arange(4)).ravel()
        base=data['target'][rows]
        for i,(place,(images,_,meta)) in enumerate(zip(places,d.loader(places,ds,labels))):
            p=int(place)
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*p:4*p+4],rtol=0,atol=0)
            feature=prior.extract(model,head,images[0],list(range(4*p,4*p+4)))
            torch.testing.assert_close(model.readout(feature).cpu(),base[4*i:4*i+4],rtol=.001,atol=3e-5)
            yield feature,base[4*i:4*i+4]
    train_features=torch.cat([f.cpu().half() for f,_ in features(train_places)])
    train_rows=(train_places[:,None]*4+np.arange(4)).ravel()
    train_base=data['target'][train_rows].cuda()
    heads={}
    for seed in (42,43,44):
        for arm,kind in [('query',RegionRouter),('shared',SharedRouter)]:
            heads[f'{arm}_{seed}']=train(agg,train_features,train_base,seed,kind)
            print('trained',arm,seed,flush=True)
    s.readout.atomic_save(OUT/'weights.pt',{k:v.state_dict() for k,v in heads.items()})
    del train_features,train_base
    torch.cuda.empty_cache()
    chunks={k:[] for k in ('base',*heads)}
    with torch.no_grad():
        for feature,base in features(held_places):
            chunks['base'].append(base)
            for name,router in heads.items():
                chunks[name].append(read(agg,feature,router).cpu())
        all_ranks={k:ranks(torch.cat(v).cuda()) for k,v in chunks.items()}
    reference=all_ranks['base']
    report={k:dict(any_view=compare(reference[0],v[0]),fixed_view=compare(reference[1],v[1]))
            for k,v in all_ranks.items()}
    np.savez_compressed(OUT/'ranks.npz',**{f'{k}_{i}':z for k,v in all_ranks.items() for i,z in enumerate(v)})
    s.write(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
