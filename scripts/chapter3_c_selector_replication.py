"""Locked 10% two-backbone conflict selector replication on untouched-by-selector queries."""
import fcntl
import os
import sys
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_conflict_selector as old
from scripts import chapter3_c_spatial_relation as spatial
from src.dataloaders.valid.pittsburgh import PittsburghDataset

s=old.s
OUT=Path('logs/chapter3_c_selector_replication_v1')


def nearest(x,q,g,coords=None):
    db=x[g].contiguous()
    scores,ids=[],[]
    for i in range(0,len(q),64):
        ix=q[i:i+64]
        sim=x[ix]@db.T
        if coords is not None:
            safe=old.graph.distance_metres(coords[ix],coords[g])>=25.
            safe[np.arange(len(ix)),np.arange(i,i+len(ix))//3]=True
            sim.masked_fill_(~torch.from_numpy(safe),-torch.inf)
        v,j=sim.topk(5)
        scores.append((v[:,0]-v[:,1]).numpy())
        ids.append(j.numpy())
    return np.concatenate(ids),np.concatenate(scores)


def signals(z,r,q,g,truth,coords=None):
    a,ga=nearest(z,q,g,coords)
    b,gb=nearest(r,q,g,coords)
    ix=np.flatnonzero(a[:,0]!=b[:,0])
    base=np.array([j in p for j,p in zip(a[:,0],truth)])
    other=np.array([j in p for j,p in zip(b[:,0],truth)])
    return ix,old.features(a[ix],b[ix],ga[ix],gb[ix]),base,other


def learn(signals):
    ix,x,base,other=signals
    y=other[ix].astype(float)-base[ix]
    m=x.mean(0)
    sd=x.std(0).clip(1e-5)
    z=(x-m)/sd
    coef=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(mean=m.tolist(),std=sd.tolist(),coef=coef.tolist(),bias=float(y.mean()),
                conflicts=len(ix),rescues=int((y>0).sum()),regressions=int((y<0).sum()))


def verify_scores(tag,signals,models):
    ix,x,base,other=signals
    k=max(1,int(len(ix)*old.RATE))
    orders={key:np.argsort(-(((x-np.array(v['mean']))/v['std'])@v['coef']),kind='stable')
            for key,v in models.items()}
    orders.update(gap=np.argsort(x[:,0],kind='stable'),random=np.random.default_rng(42).permutation(len(ix)))
    rows={'base':base.tolist(),'resnet':other.tolist()}
    switches={}
    for key,order in orders.items():
        picks=ix[order[:k]]
        v=base.copy()
        v[picks]=other[picks]
        rows[key]=v.tolist()
        switches[key]=picks.tolist()
    result=dict(queries=len(base),conflicts=len(ix),budget=k,counts={a:sum(v) for a,v in rows.items()},
                paired={a:s.exact_paired(rows['base'],v) for a,v in rows.items()},
                against_gap=s.exact_paired(rows['gap'],rows['expanded']),
                against_old=s.exact_paired(rows['old'],rows['expanded']))
    s.write(OUT/(tag+'.json'),dict(result=result,rows=rows,switches=switches))
    print(tag,len(ix),k,result['counts'],flush=True)


def gsv(model):
    data,cache,src=s.rules.context(s.rules.settings(True))
    schedule=src['config']['schedule'][:256]
    order=list(dict.fromkeys(p for batch in schedule for p in batch))
    path=old.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(old.metric.OUT/'training_bank.json')['sha256']
    bank=torch.load(path,mmap=True,weights_only=True)
    assert len(order)==3368
    for batch,ids in zip(schedule,bank['batches']):
        assert [order[j] for j in (ids[::4]//4).tolist()]==batch
    coords=bank['coords'].numpy()
    data.transform=old.res.input_transform(320)
    ds=old.MatchedPlaces(data,np.array(cache['train_indices'])[order].tolist(),99)
    path=OUT/'r_train.pt'
    if not path.exists():
        parts=[]
        for i,(images,labels,meta) in enumerate(DataLoader(ds,batch_size=4,num_workers=3)):
            a=i*16
            assert np.array_equal(coords[a:a+len(images)*4],meta['coordinates'].reshape(-1,2).numpy())
            parts.append(old.infer(model,images.flatten(0,1)))
        s.readout.atomic_save(path,torch.cat(parts))
    r=torch.load(path,mmap=True,weights_only=True)
    perm=np.random.default_rng(42).permutation(len(order))
    def split(chosen):
        q=(4*chosen[:,None]+np.arange(3)).flatten()
        g=4*chosen+3
        return signals(bank['values'],r,q,g,[[i//3] for i in range(len(q))],coords)
    previous=s.read(old.OUT/'selector.json')
    repro=learn(split(perm[:1536]))
    for key in ('conflicts','rescues','regressions'):
        assert repro[key]==previous[key],(key,repro[key],previous[key])
    models=dict(old=previous,expanded=learn(split(perm[:2688])))
    s.write(OUT/'fit.json',dict(models=models,train=perm[:2688].tolist(),validation=perm[2688:].tolist()))
    print('FIT',models['expanded'],flush=True)
    verify_scores('gsv_heldout',split(perm[2688:]),models)
    return models


@torch.inference_mode()
def test(rmodel,models,device):
    ab=s.intervention.build(s.rules.settings(True),torch.device(device))
    # Decode the same source photo once per branch with its exact native resize.
    vals=[]
    for name,size in [('ab',322),('resnet',320)]:
        ds=PittsburghDataset(Path('datasets/pitts30k-test'),old.res.input_transform(size))
        path=OUT/(name+'_test.pt')
        if not path.exists():
            buf=[]
            for images,ids in DataLoader(ds,batch_size=12,num_workers=3):
                if name=='ab':
                    v=torch.cat([ab.readout(spatial.enhanced(ab,t.to(device))).cpu() for t in images.split(2)])
                else:
                    v=old.infer(rmodel,images)
                assert int(ids[0])==sum(len(t) for t in buf)
                buf.append(v)
            s.readout.atomic_save(path,torch.cat(buf))
        vals.append(torch.load(path,mmap=True,weights_only=True))
        assert len(vals[-1])==len(ds)
        print('ENCODED test',name,len(ds),flush=True)
    g=np.arange(ds.num_references)
    q=np.arange(len(g),len(ds))
    verify_scores('pitts30k_test',signals(*vals,q,g,ds.ground_truth),models)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=s.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        device='cpu'
        if free>=4096 and os.environ.get('CUDA_VISIBLE_DEVICES')==gpu:
            torch.cuda.set_per_process_memory_fraction(.145)
            device='cuda'
        s.verify(old.OUT)
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(old.OUT/'completed.json'),
                      train=2688,hold=680,budget=.1,ridge=10,seed=42,test='pitts30k-test'),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        model=old.res.load_official_resnet(Path('.cache/boq_resnet50_official_v1'),device)
        assert old.res.tensor_hash(model)==s.read(old.prev.OTHER/'summary.json')['official_tensor_sha256']
        models=gsv(model)
        test(model,models,device)
        s.seal(OUT)
        s.verify(OUT)


if __name__=='__main__':
    main()
