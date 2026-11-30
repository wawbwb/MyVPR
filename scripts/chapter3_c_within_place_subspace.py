"""Suppress directions with high within-place variance relative to total variance."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_view_teacher as prior

s,graph=prior.s,prior.graph
OUT=Path('logs/chapter3_c_within_place_subspace_v1')
WIDTH,RANK,DELTA=256,32,.03


def within(x):
    groups=x.reshape(-1,4,x.shape[-1])
    return (groups-groups.mean(1,keepdim=True)).flatten(0,1)


def discriminant_basis(coords,axes):
    var=coords.square().mean(0)
    inv=var.clamp_min(1e-8).rsqrt()
    local=within(coords)*inv
    _,v=torch.linalg.eigh(local.T@local/len(local))
    return torch.linalg.qr(axes@(inv[:,None]*v[:,-RANK:])).Q


def apply(x,mean,basis,alpha):
    return F.normalize(x-alpha*(((x-mean)@basis)@basis.T),dim=1)


def fit(bank):
    x=bank['values']
    labels=bank['labels']
    assert torch.equal(labels,torch.arange(len(x)//4).repeat_interleave(4))
    places=np.random.default_rng(42).permutation(len(x)//4)
    cut=int(.8*len(places))
    train,hold=[x.reshape(-1,4,x.shape[-1])[p].flatten(0,1) for p in (places[:cut],places[cut:])]
    mean=train.mean(0)
    centered=train-mean
    torch.manual_seed(42)
    _,_,axes=torch.pca_lowrank(centered,q=WIDTH+16,center=False,niter=3)
    axes=axes[:,:WIDTH]
    coords=centered@axes
    # Each artificial group contains four distinct places, preserving all training views.
    grouped=coords.reshape(-1,4,WIDTH)
    perm=torch.stack([grouped[:,i].roll(i*137,0) for i in range(4)],dim=1).flatten(0,1)
    bases=dict(place=discriminant_basis(coords,axes),shuffled=discriminant_basis(perm,axes),
               total=axes[:,:RANK])
    scales,diag={},{}
    for name,basis in bases.items():
        proj=(train-mean)@basis
        def distance(a):
            y=F.normalize(train[:512]-a*(proj[:512]@basis.T),dim=1)
            return float((y-train[:512]).norm(dim=1).mean())
        lo,hi=0.,1.
        assert distance(hi)>=DELTA
        for _ in range(24):
            mid=(lo+hi)/2
            if distance(mid)<DELTA:
                lo=mid
            else:
                hi=mid
        scales[name]=hi
        u=(hold-hold.mean(0))@basis
        diag[name]=dict(alpha=hi,calibration_distance=distance(hi),
                        heldout_within_fraction=float(within(u).square().sum()/u.square().sum()),
                        heldout_distance=float((apply(hold,mean,basis,hi)-hold).norm(dim=1).mean()))
    s.write(OUT/'fit.json',dict(train_places=cut,heldout_places=len(places)-cut,diagnostics=diag))
    s.readout.atomic_save(OUT/'basis.pt',dict(mean=mean,bases=bases,scales=scales))
    return mean,bases,scales


@torch.inference_mode()
def evaluate(bank,mean,bases,scales):
    tag,values,q,g,truth,archived,coords=bank
    x=torch.from_numpy(values)
    outcomes={}
    for name in ('base',*bases):
        z=x if name=='base' else torch.cat([apply(v,mean,bases[name],scales[name]) for v in x.split(256)])
        db=z[g]
        row=[]
        for i in range(0,len(q),64):
            ix=q[i:i+64]
            gt=truth[i:i+len(ix)]
            sim=z[ix]@db.T
            if coords is not None:
                allowed=graph.distance_metres(coords[ix],coords[g])>=25.
                for j,p in enumerate(gt):
                    allowed[j,p]=True
                sim.masked_fill_(~torch.from_numpy(allowed),-torch.inf)
            row.extend(j in p for j,p in zip(sim.argmax(1).tolist(),gt))
        assert name!='base' or row==archived
        outcomes[name]=row
        print(tag,name,sum(row),flush=True)
    def summarize(rows):
        return dict(counts={k:sum(v) for k,v in rows.items()},
                    place_vs={k:s.exact_paired(v,rows['place']) for k,v in rows.items() if k!='place'})
    result=dict(all=summarize(outcomes))
    if tag.startswith('pitts'):
        ix=s.audit_query_subset()
        result['yaw']=summarize({k:[v[i] for i in ix] for k,v in outcomes.items()})
    s.write(OUT/(tag+'.json'),dict(outcomes=outcomes,summary=result))
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    source=prior.metric.OUT/'training_bank.pt'
    digest=s.sha(source)
    assert digest==s.read(prior.metric.OUT/'training_bank.json')['sha256']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=digest,seed=42,
                            width=WIDTH,rank=RANK,train_displacement=DELTA),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    model=fit(torch.load(source,weights_only=True,mmap=True))
    print('FIT',s.read(OUT/'fit.json'),flush=True)
    results={}
    for bank in graph.public_banks():
        results[bank[0]]=evaluate(bank,*model)
    bank=graph.gsv_bank()
    results[bank[0]]=evaluate(bank,*model)
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
