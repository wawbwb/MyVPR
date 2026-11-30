"""Learn single-image repeatability from two other training views; fixed full-gallery audit."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_support_view_transfer as probe
freq,prev,s=probe.freq,probe.prev,probe.s
OUT=Path('logs/chapter3_c_single_view_repeat_head_v1')
ARMS=('true','shuffled')


def targets(regions):
    # For each of the three query views, hold gallery view 3 out of its target.
    return torch.stack([torch.stack([probe.region_quality(regions[v],regions[r])>0
                         for r in range(3) if r!=v]).all(0) for v in range(3)])


def fit(x,y):
    torch.manual_seed(42)
    initial=nn.Sequential(nn.Linear(x.shape[-1],64),nn.GELU(),nn.Linear(64,1)).cuda()
    heads=nn.ModuleDict({k:copy.deepcopy(initial) for k in ARMS})
    optim=torch.optim.AdamW(heads.parameters(),lr=.001)
    gen=torch.Generator().manual_seed(3107)
    perms=torch.rand(len(y),100,generator=gen).argsort(1)
    yy={'true':y,'shuffled':y.gather(1,perms)}
    pos_weight=((~y).sum()/y.sum()).cuda()
    for epoch in range(12):
        for ix in torch.randperm(len(y),generator=gen).split(48):
            z=x[ix].cuda().float()
            optim.zero_grad(set_to_none=True)
            loss=sum(F.binary_cross_entropy_with_logits(heads[k](z).squeeze(-1),
                     yy[k][ix].cuda().float(),pos_weight=pos_weight) for k in ARMS)
            loss.backward()
            optim.step()
    return heads.eval()


@torch.no_grad()
def extract(groups,labels,ds,cap,bank,model,heads=None):
    xs,ys=[],[]
    result={k:[] for k in ARMS}
    logits={k:[] for k in ARMS}
    loader=DataLoader(Subset(ds,[labels[int(p)] for p in groups]),batch_size=1,num_workers=2)
    for place,(imgs,_,meta) in zip(groups.tolist(),loader):
        rows=slice(4*place,4*place+4)
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][rows],rtol=0,atol=0)
        _,last=cap(imgs[0].cuda())
        z=freq.regions(last)
        ys.append(targets(z).cpu())
        if heads is None:
            xs.append(z[:3].cpu().half())
            continue
        _,_,res=model.neck((last,last,last))
        enhanced=last+s.budget.allocate(last*(1-4e-6),res,torch.ones_like(res[:,0]))
        torch.testing.assert_close(model.readout(enhanced.contiguous()).cpu(),bank['values'][rows],rtol=.001,atol=.00003)
        for k in ARMS:
            pred=heads[k](z).squeeze(-1)
            logits[k].append(pred[:3].cpu())
            # Match the distribution of gain across both arms for each image.
            w=.75+.5*pred.argsort(1).argsort(1).float()/99
            mask=w.reshape(4,1,10,10).repeat_interleave(2,2).repeat_interleave(2,3)
            result[k].append(model.readout((enhanced*mask).contiguous()).cpu())
    if heads is None:
        return torch.cat(xs),torch.cat(ys)
    return dict(y=torch.cat(ys),logits={k:torch.cat(v) for k,v in logits.items()},
                desc={k:torch.cat(v) for k,v in result.items()})


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.11)
    assert torch.cuda.mem_get_info()[0]>3300*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    path=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(freq.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(path),epochs=12,seed=42,
                    width=64,weight_range=[.75,1.25]),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    bank=torch.load(path,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    train,hold=p.tensor_split([int(.6*len(p))])
    allp=torch.arange(len(bank['values'])//4)
    gallery=allp[~torch.isin(allp,train)]
    extra=allp[~torch.isin(allp,p)]
    cal=torch.cat((hold,extra[np.random.default_rng(3107).choice(len(extra),len(hold),replace=False)]))
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(12,))
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(row)//4:label for batch,ids in zip(schedule,bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=freq.audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    headfile=OUT/'heads.pt'
    if not headfile.exists():
        x,y=extract(train,labels,ds,cap,bank,model)
        heads=fit(x,y)
        s.readout.atomic_save(headfile,heads.cpu().state_dict())
        del x,y
    heads=nn.ModuleDict({k:nn.Sequential(nn.Linear(768,64),nn.GELU(),nn.Linear(64,1)) for k in ARMS})
    heads.load_state_dict(torch.load(headfile,weights_only=True))
    heads.cuda().eval()
    print('heads ready',len(train),'training places',flush=True)
    chunks=[]
    for i,group in enumerate(gallery.split(80)):
        f=OUT/f'shard_{i:02}.pt'
        if not f.exists():
            s.readout.atomic_save(f,extract(group,labels,ds,cap,bank,model,heads))
        chunks.append(torch.load(f,mmap=True,weights_only=True))
        print('shard',i+1,flush=True)
    cap.close()
    truth=torch.arange(len(gallery)).repeat_interleave(3)
    ranks={}
    for k in ('base',*ARMS):
        v=(bank['values'][(gallery[:,None]*4+torch.arange(4)).flatten()] if k=='base'
           else torch.cat([c['desc'][k] for c in chunks]))
        db=v[3::4].cuda()
        q=v.reshape(len(gallery),4,-1)[:,:3].reshape(-1,v.shape[-1])
        ranks[k]=np.concatenate([prev.ranks(x.cuda()@db.T,t) for x,t in zip(q.split(64),truth.split(64))])
        del db
    y=torch.cat([c['y'] for c in chunks]).numpy()
    pred={k:torch.cat([c['logits'][k] for c in chunks]).numpy() for k in ARMS}
    splits=torch.isin(gallery,cal).repeat_interleave(3).numpy()
    report={}
    for name,sel in [('cal',splits),('test',~splits)]:
        target=y[sel]
        old=ranks['base'][sel]
        assert np.array_equal(np.load(prev.OUT/'ranks.npz')[name+'_base'],old)
        out=dict(queries=len(old),positive_fraction=float(target.mean()))
        for k in ARMS:
            rr=ranks[k][sel]
            out[k]=prev.metrics(old,rr)
            out[k]['region_ap']=float(average_precision_score(target.flatten(),pred[k][sel].flatten()))
            for kk in (1,10):
                out[k][str(kk)]['vs_base_ci_pp']=freq.interval((rr<=kk).astype(float)-(old<=kk))
        out['true_minus_shuffle_ci_pp']={str(kk):freq.interval((ranks['true'][sel]<=kk).astype(float)-(ranks['shuffled'][sel]<=kk)) for kk in (1,10)}
        report[name]=out
    s.write(OUT/'comparison.json',report)
    np.savez_compressed(OUT/'query_ranks.npz',cal=splits,**ranks)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
