"""Expanded training support and predeclared tail checkpoint averaging for the mid-layer residual."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_mid_layout as m
s,d,region=m.s,m.d,m.region
OUT=Path('logs/chapter3_c_mid_expanded_swa_v1')


def train(heads,x,b):
    rng=np.random.default_rng(42)
    optim=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    avg={}
    labels=torch.arange(len(x),device='cuda')//4
    for step in range(768):
        places=rng.choice(len(x)//4,32,replace=False)
        ix=torch.as_tensor(places*4+rng.integers(4,size=32),device='cuda')
        inputs=torch.cat((x[ix],x[ix]),1)
        optim.zero_grad(set_to_none=True)
        for h in heads.values():
            z=F.normalize(b[ix]+h(inputs))
            score=(z@b.T/.05).scatter(1,ix[:,None],-torch.inf)
            pos=labels[ix,None]==labels[None,:]
            loss=(score.logsumexp(1)-score.masked_fill(~pos,-torch.inf).logsumexp(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        if step+1 in (384,512,640,768):
            for k,v in heads.state_dict().items():
                avg[k]=avg.get(k,0)+v.detach().cpu()*.25
        if (step+1)%256==0:
            print('step',step+1,flush=True)
    return avg


@torch.inference_mode()
def collect(model,cap,proj,fitted,places,ds,labels,bank):
    xs,base=[],[]
    for i,(imgs,_,meta) in enumerate(d.loader(places,ds,labels)):
        p=int(places[i])
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*p:4*p+4],rtol=0,atol=0)
        maps,last=cap(imgs[0].cuda())
        mid=F.layer_norm(maps[10].permute(0,2,3,1),(768,))@proj
        xs.append(F.adaptive_avg_pool2d(mid.permute(0,3,1,2),(4,4)).cpu())
        _,_,raw=model.neck((last,last,last))
        pred=fitted(region.predictor.regional_features(last)).squeeze(-1)
        w=region.predictor.multipliers(last[:,:1],raw.norm(dim=1,keepdim=True).cpu(),pred.cpu(),list(range(4*p,4*p+4)))[1].cuda()
        delta=s.budget.allocate(last*(1-4e-6),raw,w)
        z=model.readout((last+delta).contiguous())
        if i%100==0:
            official=region.encode(model,fitted,imgs[0].cuda(),list(range(4*p,4*p+4)))[1]
            torch.testing.assert_close(z.cpu(),torch.from_numpy(official),rtol=.001,atol=3e-5)
        base.append(z.cpu())
    return torch.cat(xs),torch.cat(base)


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    heads=m.build_heads(12288)
    if not (OUT/'weights.pt').exists():
        args=s.rules.settings(True)
        bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
        data=torch.load(m.OUT/'train.pt',map_location='cpu',weights_only=True)
        prior_places=data['places']
        schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
        labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
        extra=np.array(sorted(set(labels)-set(prior_places.tolist())))
        new=torch.tensor(np.random.default_rng(824).choice(extra,1536-len(prior_places),replace=False))
        ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
        model=s.intervention.build(args,torch.device('cuda')).eval()
        cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
        proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
        x,b=collect(model,cap,proj,region.predictor.load_head().cuda().eval(),new,ds,labels,bank)
        cap.close()
        del model,bank,cap
        x=torch.cat((data['x'],x)).cuda()
        b=torch.cat((data['target'],b)).cuda()
        avg=train(heads,x,b)
        s.readout.atomic_save(OUT/'weights.pt',dict(last=heads.state_dict(),avg=avg,train=torch.cat((prior_places,new))))
        del x,b,data
    saved=torch.load(OUT/'weights.pt',weights_only=True,map_location='cpu')
    summary={}
    with torch.inference_mode():
        for ds,entry in zip(s.retrieval.benchmark_datasets(322),m.graph.public_banks()):
            tag,uniform,q,g,truth,_,_=entry
            folder=region.OUT/tag
            v=np.empty_like(uniform)
            assert s.retrieval.load_shards(folder/'predicted',len(ds),v)==len(ds)
            x=torch.load(m.OUT/f'{tag}_inputs.pt',weights_only=True)
            old=np.load(Path('logs/chapter3_c_mid_regional_fit_v1')/f'{tag}_predicted.npz')
            hits={'base':old['base']}
            for arm in ('last','avg'):
                heads.load_state_dict(saved[arm])
                batch=m.evaluate(heads.eval(),x,v,q,g,truth)
                hits.update({arm+'_'+k:h for k,h in batch.items()})
            summary[tag]={k:h.sum(0).tolist() for k,h in hits.items()}
            np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
            s.write(OUT/'summary.json',summary)
            print(tag,summary[tag],flush=True)

if __name__=='__main__':
    main()
