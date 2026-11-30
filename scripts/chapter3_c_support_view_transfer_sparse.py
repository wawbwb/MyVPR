"""Test two independent support views against frozen hardest-negative pairs."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_place_frequency as freq
s,prev=freq.s,freq.prev
OUT=Path('logs/chapter3_c_support_view_transfer_sparse_v1')


def region_quality(query,ref):
    sim=query@ref.T
    value,j=sim.max(1)
    mutual=sim.argmax(0)[j]==torch.arange(len(query),device=query.device)
    return value.clamp_min(0)*mutual


def ci(rows,delta):
    places,idx=np.unique(rows//4,return_inverse=True)
    sums=np.bincount(idx,weights=delta)
    counts=np.bincount(idx)
    boots=np.random.default_rng(42).integers(len(places),size=(4000,len(places)))
    return np.quantile(sums[boots].sum(1)/counts[boots].sum(1),[.025,.975]).tolist()


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.07)
    assert torch.cuda.mem_get_info()[0]>2100*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.verify(freq.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(freq.OUT/'completed.json'),
                    kept='positive_both',seed=42,shuffles=16),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    prior=np.load(freq.OUT/'queries.npz')
    bank=torch.load(prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    qry=torch.from_numpy(prior['q'])
    gal=torch.unique(qry//4)
    refs=4*gal+3
    db=bank['values'][refs].cuda()
    neg=[]
    margins=[]
    for q in qry.split(64):
        sim=bank['values'][q].cuda()@db.T
        truth=torch.searchsorted(gal,q//4).cuda()[:,None]
        pos=sim.gather(1,truth)[:,0]
        sim.scatter_(1,truth,-torch.inf)
        best,choice=sim.max(1)
        neg.extend(refs[choice.cpu()].tolist())
        margins.extend((pos-best).cpu().tolist())
    del db
    margins=np.array(margins)
    assert np.array_equal(margins<0,prior['base']>1)
    # Within each split, pair each mistake with one correct query of similar absolute margin.
    trials=[]
    for cal in (True,False):
        split=prior['cal']==cal
        pool=np.flatnonzero(split&(margins>0)).tolist()
        for i in np.flatnonzero(split&(margins<0)):
            j=min(pool,key=lambda v:abs(margins[v]+margins[i]))
            pool.remove(j)
            trials.extend((i,j))
    needed=set()
    for i in trials:
        q=int(qry[i])
        needed.update(range(4*(q//4),4*(q//4)+4))
        needed.add(neg[i])
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(12,))
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(row)//4:label for batch,ids in zip(schedule,bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=freq.audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    patch={}
    for place in sorted({r//4 for r in needed}):
        imgs,_,meta=ds[labels[place]]
        for v,img in enumerate(imgs):
            row=4*place+v
            if row in needed:
                torch.testing.assert_close(bank['coords'][row],meta['coordinates'][v],atol=0,rtol=0)
                _,x=cap(img[None].cuda())
                patch[row]=freq.regions(x)[0].cpu()
    cap.close()
    records=[]
    for i in trials:
        q=int(qry[i])
        start=4*(q//4)
        a=patch[q].cuda()
        supports=[region_quality(a,patch[r].cuda()) for r in range(start,start+3) if r!=q]
        repeat=torch.minimum(*supports)
        # Stable random tie order avoids systematically preferring upper patches with zero support.
        rng=np.random.default_rng(127000+q)
        perm=torch.tensor(rng.permutation(100),device='cuda')
        selected=perm[repeat[perm]>0]
        count=len(selected)
        diff=region_quality(a,patch[start+3].cuda())-region_quality(a,patch[neg[i]].cuda())
        shuffled=torch.tensor(np.stack([rng.permutation(100)[:count] for _ in range(16)]),device='cuda')
        records.append([q,neg[i],int(prior['cal'][i]),margins[i],int((repeat>0).sum()),float(diff.mean()),
                        float(diff[selected].mean()) if count else float(diff.mean()),*(diff[shuffled].mean(1).tolist() if count else [float(diff.mean())]*16)])
    arr=np.array(records)
    np.save(OUT/'pairs.npy',arr)
    report={}
    for key,part in [('cal',arr[arr[:,2]==1]),('hold',arr[arr[:,2]==0])]:
        out={}
        for name,x in [('errors',part[part[:,3]<0]),('controls',part[part[:,3]>0]),('all',part)]:
            real=x[:,6]
            rand=x[:,7:]
            advantage=real-rand.mean(1)
            wins=(real>0).astype(float)-(rand>0).mean(1)
            out[name]=dict(n=len(x),regions_median=float(np.median(x[:,4])),
                no_support=int((x[:,4]==0).sum()),unweighted_correct=int((x[:,5]>0).sum()),
                real_correct=int((real>0).sum()),shuffle_correct=(rand>0).sum(0).tolist(),
                margin_adv=float(advantage.mean()),margin_ci=ci(x[:,0].astype(int),advantage),
                accuracy_adv_ci=ci(x[:,0].astype(int),wins))
        report[key]=out
    s.write(OUT/'comparison.json',report)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
