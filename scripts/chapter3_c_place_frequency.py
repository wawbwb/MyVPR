"""Place-frequency prior estimated on disjoint development places and applied before BoQ."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_l12_local_evidence as audit
prev,s=audit.prev,audit.s
OUT=Path('logs/chapter3_c_place_frequency_v1')


def regions(x):
    return F.normalize(F.avg_pool2d(x,2).flatten(2).transpose(1,2),dim=-1)


def place_max(q,ref):
    return (q@ref.flatten(0,1).T).reshape(len(q),len(ref),100).amax(2)


def interval(delta):
    by_place=delta.reshape(-1,3).mean(1)
    ix=np.random.default_rng(42).integers(len(by_place),size=(3000,len(by_place)))
    return (100*np.quantile(by_place[ix].mean(1),[.025,.975])).tolist()


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.065)
    assert torch.cuda.mem_get_info()[0]>2100*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    f=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(prev.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(f),reference_places=96,
                    seed=717,quantile=.9,shrink=.5,base_source=s.sha(prev.OUT/'completed.json')),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    tr,hold=p.tensor_split([int(.6*len(p))])
    allp=torch.arange(len(bank['values'])//4)
    gallery=allp[~torch.isin(allp,tr)]
    extra=allp[~torch.isin(allp,p)]
    cal=torch.cat((hold,extra[np.random.default_rng(3107).choice(len(extra),len(hold),replace=False)]))
    dev=tr[np.random.default_rng(717).choice(len(tr),96,replace=False)]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(12,))
    cache=s.read(args.cache/'contract.json')
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(row)//4:label for batch,ids in zip(schedule,bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=audit.MatchedPlaces(prev.dataset(args),cache['train_indices'],99)
    ref=[]
    for place in dev.tolist():
        imgs,_,meta=ds[labels[place]]
        torch.testing.assert_close(meta['coordinates'][3],bank['coords'][4*place+3],rtol=0,atol=0)
        _,last=cap(imgs[3:4].cuda())
        ref.append(regions(last)[0])
    ref=torch.stack(ref)
    inter=[]
    for i,q in enumerate(ref):
        maxima=place_max(q,ref)
        keep=torch.arange(len(ref),device='cuda')!=i
        inter.append(maxima[:,keep].flatten())
    threshold=torch.quantile(torch.cat(inter),.9)
    del inter
    # Freeze the initial hardest negative for every baseline Top-1 error.
    gt=torch.arange(len(gallery)).repeat_interleave(3)
    qry=(4*gallery[:,None]+torch.arange(3)).flatten()
    dbrows=4*gallery+3
    db=bank['values'][dbrows].cuda()
    failures=[]
    for a,b in zip(qry.split(64),gt.split(64)):
        best=(bank['values'][a].cuda()@db.T).argmax(1).cpu()
        failures.extend((int(q),int(dbrows[p]),int(dbrows[n])) for q,p,n in zip(a,b,best) if p!=n)
    del db
    need={r for t in failures for r in t}
    maps={}
    arms=['real','shuffle']
    collection={arm:[] for arm in arms}
    for i,group in enumerate(gallery.split(80)):
        path=OUT/f'shard_{i:02}.pt'
        if not path.exists():
            desc={arm:[] for arm in arms}
            partial={}
            loader=DataLoader(Subset(ds,[labels[int(p)] for p in group]),batch_size=1,num_workers=2)
            for j,(imgs,_,meta) in enumerate(loader):
                place=int(group[j])
                torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],atol=0,rtol=0)
                for v,img in enumerate(imgs[0]):
                    row=4*place+v
                    _,last=cap(img[None].cuda())
                    q=regions(last)[0]
                    count=(place_max(q,ref)>=threshold).sum(1)
                    if row in need:
                        partial[row]=(q.cpu().half(),count.cpu())
                    weight=(1+count.float()).rsqrt()
                    weight=.5+.5*weight/weight.mean()
                    perm=torch.as_tensor(np.random.default_rng(41000+row).permutation(100),device='cuda')
                    _,_,res=model.neck((last,last,last))
                    enhanced=last+s.budget.allocate(last*(1-4e-6),res,torch.ones_like(res[:,0]))
                    base=model.readout(enhanced.contiguous())
                    torch.testing.assert_close(base.cpu()[0],bank['values'][row],rtol=.001,atol=.00003)
                    for arm,w in zip(arms,(weight,weight[perm])):
                        mask=w.reshape(1,1,10,10).repeat_interleave(2,2).repeat_interleave(2,3)
                        desc[arm].append(model.readout((enhanced*mask).contiguous()).cpu())
            s.readout.atomic_save(path,dict(desc={k:torch.cat(v) for k,v in desc.items()},maps=partial))
        cached=torch.load(path,mmap=True,weights_only=True)
        maps.update(cached['maps'])
        for arm in arms:
            collection[arm].append(cached['desc'][arm])
        print('shard',i+1,flush=True)
    cap.close()
    del model,ref
    scores={}
    for arm in ['base',*arms]:
        v=bank['values'][(4*gallery[:,None]+torch.arange(4)).flatten()] if arm=='base' else torch.cat(collection[arm])
        db=v[3::4].cuda()
        queries=v.reshape(len(gallery),4,-1)[:,:3].reshape(-1,v.shape[-1])
        scores[arm]=np.concatenate([prev.ranks(x.cuda()@db.T,t) for x,t in zip(queries.split(64),gt.split(64))])
        del db
    # Mean reference-place count of query cells supporting strongest consistent displacement.
    def common(q,r):
        a,count=maps[q]
        b,_=maps[r]
        sim=a.cuda().float()@b.cuda().float().T
        val,j=sim.max(1)
        i=torch.arange(100,device='cuda')
        ok=sim.argmax(0)[j]==i
        i,j,val=i[ok],j[ok],val[ok].clamp_min(0)
        dx,dy=j%10-i%10,j//10-i//10
        support=((dx[:,None]-dx).abs()<=1)&((dy[:,None]-dy).abs()<=1)
        return float(count.cuda()[i[support[(support*val).sum(1).argmax()]]].float().mean())
    stats=[(q,common(q,p),common(q,n)) for q,p,n in failures]
    report={'threshold':float(threshold)}
    base=scores['base']
    splits=torch.isin(qry//4,cal).numpy()
    for name,subset in [('cal',splits),('test',~splits)]:
        old=np.load(prev.OUT/'ranks.npz')[name+'_base']
        assert np.array_equal(base[subset],old)
        sample=np.array([t for t in stats if (t[0]//4 in cal)==(name=='cal')])
        diff=sample[:,2]-sample[:,1]
        result=dict(error_queries=len(diff),negative_commoner=int((diff>0).sum()),mean_count_diff=float(diff.mean()))
        for arm in arms:
            rr=scores[arm][subset]
            result[arm]=prev.metrics(old,rr)
            for k in (1,10):
                result[arm][str(k)]['ci_pp']=interval((rr<=k).astype(float)-(old<=k))
        result['real_minus_shuffle_ci_pp']={str(k):interval((scores['real'][subset]<=k).astype(float)-(scores['shuffle'][subset]<=k)) for k in (1,10)}
        report[name]=result
    np.savez_compressed(OUT/'queries.npz',q=qry.numpy(),cal=splits,errors=np.array(stats),**scores)
    s.write(OUT/'comparison.json',report)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
