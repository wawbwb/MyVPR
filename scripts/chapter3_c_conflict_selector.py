"""GSV-trained switch utility at a fixed conflict budget, no public tuning."""
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_backbone_complement as prev
from scripts import chapter3_c_metric_projection as metric
from scripts import resnet_module_transfer as res
from scripts.train_slgd import MatchedPlaces

s,graph=prev.s,prev.graph
OUT=Path('logs/chapter3_c_conflict_selector_v1')
RATE=.10


@torch.inference_mode()
def infer(model,images):
    return torch.cat([model(part.to(next(model.parameters()).device)).cpu() for part in images.split(2)])


def features(a,b,ga,gb):
    overlap=np.array([len(set(x)&set(y))/5 for x,y in zip(a[:,:5],b[:,:5])])
    return np.column_stack((ga,gb,overlap,(a[:,:5]==b[:,:1]).any(1),(b[:,:5]==a[:,:1]).any(1)))


def train(model):
    args=s.rules.settings(True)
    data,cache,src=s.rules.context(args)
    schedule=src['config']['schedule'][:256]
    order=list(dict.fromkeys(p for batch in schedule for p in batch))
    bankpath=metric.OUT/'training_bank.pt'
    assert s.sha(bankpath)==s.read(metric.OUT/'training_bank.json')['sha256']
    bank=torch.load(bankpath,mmap=True,weights_only=True)
    for batch,ids in zip(schedule,bank['batches']):
        assert [order[j] for j in (ids[::4]//4).tolist()]==batch
    chosen=np.random.default_rng(42).permutation(len(order))[:1536]
    indices=np.array(cache['train_indices'])[[order[i] for i in chosen]].tolist()
    data.transform=res.input_transform(320)
    loader=DataLoader(MatchedPlaces(data,indices,99),batch_size=4,num_workers=2)
    rows=(4*chosen[:,None]+np.arange(4)).flatten()
    z=bank['values'][rows]
    coords=bank['coords'][rows].numpy()
    rb=[]
    for i,(images,labels,meta) in enumerate(loader):
        a=i*16
        assert np.array_equal(coords[a:a+images.shape[0]*4],meta['coordinates'].reshape(-1,2).numpy())
        rb.append(infer(model,images.flatten(0,1)))
    r=torch.cat(rb)
    q=np.flatnonzero(np.arange(len(z))%4!=3)
    g=np.arange(3,len(z),4)
    safe=graph.distance_metres(coords[q],coords[g])>=25.
    truth=q//4
    safe[np.arange(len(q)),truth]=True
    def nearest(x):
        val,idx=(x[q]@x[g].T).masked_fill(~torch.from_numpy(safe),-torch.inf).topk(5)
        return idx.numpy(),(val[:,0]-val[:,1]).numpy()
    a,ga=nearest(z)
    b,gb=nearest(r)
    conflict=a[:,0]!=b[:,0]
    target=(b[:,0]==truth).astype(float)-(a[:,0]==truth).astype(float)
    x=features(a,b,ga,gb)[conflict]
    y=target[conflict]
    assert (y>0).any() and (y<0).any()
    mean=x.mean(0)
    std=x.std(0).clip(1e-5)
    norm=(x-mean)/std
    coef=np.linalg.solve(norm.T@norm+10*np.eye(x.shape[1]),norm.T@(y-y.mean()))
    s.write(OUT/'selector.json',dict(mean=mean.tolist(),std=std.tolist(),coef=coef.tolist(),bias=float(y.mean()),
            places=len(chosen),conflicts=len(y),rescues=int((y>0).sum()),regressions=int((y<0).sum())))
    return mean,std,coef


def public(ds,bank,model,selector):
    name=ds.dataset_name
    tag,values,q,g,gt,archived,_=bank
    assert tag==name+'_322' and s.retrieval.metadata(ds)==s.read(graph.PUBLIC/tag/'contract.json')['data']
    bdata=s.read(prev.OTHER/(name+'_320.json'))
    assert hashlib.sha256('\n'.join(map(str,np.concatenate((ds.dbImages,ds.qImages)))).encode()).hexdigest()==bdata['image_order_sha256']
    a=np.array(s.read(graph.PUBLIC/tag/'boq.json')['predictions'])
    b=np.array(bdata['predictions'])
    ix=np.flatnonzero(a[:,0]!=b[:,0])
    ga=np.array([values[q[i]]@(values[g[a[i,0]]]-values[g[a[i,1]]]) for i in ix])
    # Only the two archived ResNet candidates are needed to recover its actual score gap.
    needed=np.unique(np.concatenate((q[ix],g[b[ix,:2]].flatten())))
    ds.transform=res.input_transform(320)
    desc={}
    for images,ids in DataLoader(Subset(ds,needed.tolist()),batch_size=12,num_workers=2):
        desc.update(zip(ids.tolist(),infer(model,images)))
    gb=np.array([float(desc[q[i]]@(desc[g[b[i,0]]]-desc[g[b[i,1]]])) for i in ix])
    assert min(ga)>-.0001 and min(gb)>-.0001
    mean,std,coef=selector
    scores=((features(a[ix],b[ix],ga,gb)-mean)/std)@coef
    k=max(1,int(len(ix)*RATE))
    base=np.asarray(archived,bool)
    other=np.array([j in p for j,p in zip(b[:,0],gt)])
    assert other.tolist()==bdata['outcomes']
    rows={'base':base.tolist()}
    for arm,order in [('selector',np.argsort(-scores,kind='stable')),('gap',np.argsort(ga,kind='stable')),
                      ('random',np.random.default_rng(42).permutation(len(ix)))]:
        picks=ix[order[:k]]
        out=base.copy()
        out[picks]=other[picks]
        rows[arm]=out.tolist()
    def summary(r):
        return {arm:dict(correct=sum(v),paired=s.exact_paired(r['base'],v)) for arm,v in r.items()}
    result=dict(conflicts=len(ix),switches=k,all=summary(rows),
                selector_vs_gap=s.exact_paired(rows['gap'],rows['selector']))
    if name.startswith('pitts'):
        yaw=s.audit_query_subset()
        result['yaw']=summary({a:[v[i] for i in yaw] for a,v in rows.items()})
    s.write(OUT/(name+'.json'),dict(rows=rows,result=result))
    print(name,len(ix),k,{k:v['correct'] for k,v in result['all'].items()},flush=True)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=s.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        device='cpu'
        if free>=2304 and os.environ.get('CUDA_VISIBLE_DEVICES')==gpu:
            torch.cuda.set_per_process_memory_fraction(.065)
            device='cuda'
        s.verify(prev.OUT)
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),parent=s.sha(prev.OUT/'completed.json'),
                       rate=RATE,seed=42,train_places=1536,ridge=10),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        model=res.load_official_resnet(Path('.cache/boq_resnet50_official_v1'),device)
        assert res.tensor_hash(model)==s.read(prev.OTHER/'summary.json')['official_tensor_sha256']
        if (OUT/'selector.json').exists():
            state=s.read(OUT/'selector.json')
            selector=tuple(np.asarray(state[k]) for k in ('mean','std','coef'))
        else:
            selector=train(model)
        print('FIT',s.read(OUT/'selector.json'),flush=True)
        for ds,bank in zip(s.retrieval.benchmark_datasets(320),graph.public_banks()):
            public(ds,bank,model,selector)
        s.seal(OUT)
        s.verify(OUT)


if __name__=='__main__':
    main()
