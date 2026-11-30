"""Matched local/global correction heads and a disjoint frozen-query replication."""
import copy
import fcntl
import os
import sys
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_masked_ranking as old
from scripts.train_slgd import MatchedPlaces

s=old.s
OUT=Path('logs/chapter3_c_visible_recovery_v1')
MODES=('clean','random','high')


@torch.inference_mode()
def extract(model,v,ids,clean):
    agg=model.visual.aggregator
    x=agg.proj_c(s.context.native_feature_layout(v))
    x=agg.norm_input(x.flatten(2).transpose(1,2))
    x,_,_=agg.boqs[0](x)
    last=agg.boqs[1]
    x=last.encoder(x)
    q=last.queries.repeat(len(x),1,1)
    q=last.norm_q(q+last.self_attn(q,q,q)[0])
    _,att=last.cross_attn(q,x,x,average_attn_weights=False)
    heat=att.mean((1,2)).reshape(-1,2,10,2,10).sum((2,4)).reshape(-1,4)
    grid=torch.arange(20,device=v.device)
    grid=(grid[:,None]//10)*2+grid[None,:]//10
    rand=torch.tensor([np.random.default_rng(42000+int(i)).integers(4) for i in ids],device=v.device)
    out={}
    for mode,where in [('clean',None),('random',rand),('high',heat.argmax(1))]:
        visible=v if where is None else v.masked_fill((grid==where[:,None,None])[:,None],0.)
        out[mode]=clean if mode=='clean' else model.readout(visible.contiguous()).cpu()
        out['local_'+mode]=F.normalize(F.avg_pool2d(visible,5).flatten(1),dim=1).cpu()
    return out


def correction(head,base,source):
    delta=head.up(F.gelu(head.down(source)*source.shape[1]**.5))
    return F.normalize(base+.15*delta/(1+delta.norm(dim=1,keepdim=True)),dim=1)


def fit(bank,train,rows,maps,rng):
    tr,z=old.subset(rows,maps,train)
    torch.manual_seed(42)
    template=old.prior.Head()
    heads=torch.nn.ModuleDict({k:copy.deepcopy(template) for k in ('global','local')})
    opt=torch.optim.AdamW(heads.parameters(),lr=.0005,weight_decay=.0001)
    tdb=bank['values'][train*4+3]
    teacher=z['clean']@tdb.T
    ok=torch.from_numpy(old.prior.graph.distance_metres(bank['coords'][tr].numpy(),bank['coords'][train*4+3].numpy())>=25.)
    ok|=tr[:,None]//4==train[None,:]
    for _ in range(256):
        ix=rng.choice(len(tr),64,replace=False)
        valid=ok[ix]
        target=(teacher[ix]/.05).masked_fill(~valid,-1e4).softmax(1)
        opt.zero_grad(set_to_none=True)
        for name,head in heads.items():
            source=z['high' if name=='global' else 'local_high'][ix]
            pred=correction(head,z['high'][ix],source)
            sim=(pred@tdb.T/.05).masked_fill(~valid,-1e4)
            loss=F.kl_div(sim.log_softmax(1),target,reduction='batchmean')+.1*(1-(pred*z['clean'][ix]).sum(1)).mean()
            if not loss.isfinite():
                raise ValueError('Invalid loss')
            loss.backward()
        opt.step()
    s.readout.atomic_save(OUT/'heads.pt',heads.state_dict())
    return heads.eval()


@torch.inference_mode()
def evaluate(name,bank,train,rows,maps,heads):
    val,z=old.subset(rows,maps,torch.unique(rows//4))
    gallery=torch.arange(len(bank['values'])//4)
    refs=4*gallery[~torch.isin(gallery,train)]+3
    truth=torch.searchsorted(refs//4,val//4)
    assert torch.equal(refs[truth]//4,val//4)
    safe=torch.from_numpy(old.prior.graph.distance_metres(bank['coords'][val].numpy(),bank['coords'][refs].numpy())>=25.)
    safe.scatter_(1,truth[:,None],False)
    db=bank['values'][refs]
    ranks={}
    for mode in MODES:
        base=z[mode]
        ranks[mode]=old.ranking(base,db,truth,safe)
        for k,h in heads.items():
            source=z['local_'+mode] if k=='local' else base
            pred=torch.cat([correction(h,a,b) for a,b in zip(base.split(128),source.split(128))])
            ranks[k+'_'+mode]=old.ranking(pred,db,truth,safe)
    if name=='original':
        with np.load(old.OUT/'query_ranks.npz') as previous:
            assert np.array_equal(previous['ids'],val.numpy())
            for m in MODES:
                assert np.array_equal(previous[m],ranks[m]),m
    np.savez_compressed(OUT/(name+'_ranks.npz'),ids=val.numpy(),**ranks)
    results={}
    for mode in MODES:
        rr={k:ranks[mode if k=='base' else k+'_'+mode] for k in ('base','global','local')}
        diff=(1/rr['local']-1/rr['global']).reshape(-1,3).mean(1)
        boot=diff[np.random.default_rng(42).integers(len(diff),size=(3000,len(diff)))].mean(1)
        results[mode]=dict(correct={k:int((v==1).sum()) for k,v in rr.items()},
               mrr={k:float((1/v).mean()) for k,v in rr.items()},
               ci=np.quantile(boot,[.025,.975]).tolist(),local_vs={k:s.exact_paired(
               (v==1).tolist(),(rr['local']==1).tolist()) for k,v in rr.items() if k!='local'})
    s.write(OUT/(name+'.json'),dict(queries=len(val),gallery=len(db),metrics=results))
    print(name,{m:r['correct'] for m,r in results.items()},flush=True)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=s.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        device='cpu'
        if free>=2450 and os.environ.get('CUDA_VISIBLE_DEVICES')==gpu:
            torch.cuda.set_per_process_memory_fraction(.065)
            device='cuda'
        s.verify(old.OUT)
        path=old.prior.metric.OUT/'training_bank.pt'
        assert s.sha(path)==s.read(old.prior.metric.OUT/'training_bank.json')['sha256']
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),parent=s.sha(old.OUT/'completed.json'),
            seed=42,replication_seed=43,replication_places=512,steps=256),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        bank=torch.load(path,mmap=True,weights_only=True)
        args=s.rules.settings(True)
        model=s.intervention.build(args,torch.device(device))
        buf={}
        def add(ids,v):
            clean=bank['values'][ids]
            torch.testing.assert_close(model.readout(v.contiguous()).detach().cpu(),clean,rtol=1e-4,atol=2e-5)
            values=extract(model,v,ids,clean)
            for j,i in enumerate(ids.tolist()):
                buf[i]={k:v[j] for k,v in values.items()}
        def collect():
            rows=torch.tensor(sorted(buf))
            return rows,{k:torch.stack([buf[j][k] for j in rows.tolist()]) for k in buf[int(rows[0])]}
        for i in range(64):
            path=old.spatial.OUT/'training_cache'/f'{i:04d}.pt'
            assert s.sha(path)==s.read(path.with_suffix('.json'))['sha256']
            row=torch.load(path,mmap=True,weights_only=True)
            ids=bank['batches'][i]
            for j in range(0,len(ids),4):
                if int(ids[j]) not in buf:
                    add(ids[j:j+4],row['features'][j:j+4].to(device))
        rows,maps=collect()
        buf.clear()
        places=torch.unique(rows//4)
        rng=np.random.default_rng(42)
        p=places[rng.permutation(len(places))]
        split=int(.6*len(p))
        train,hold=p[:split],p[split:]
        rng.integers(len(hold),size=(3000,len(hold)))
        heads=fit(bank,train,rows,maps,rng)
        keep=torch.isin(rows//4,hold)
        evaluate('original',bank,train,rows[keep],{k:v[keep] for k,v in maps.items()},heads)
        del maps
        others=np.setdiff1d(np.arange(len(bank['values'])//4),places.numpy())
        chosen=np.sort(np.random.default_rng(43).choice(others,512,replace=False))
        data,cache,src=s.rules.context(args)
        order=list(dict.fromkeys(p for batch in src['config']['schedule'][:256] for p in batch))
        indices=np.array(cache['train_indices'])[[order[i] for i in chosen]].tolist()
        loader=DataLoader(MatchedPlaces(data,indices,99),batch_size=1,num_workers=2)
        for place,(images,_,meta) in zip(chosen,loader):
            ids=torch.arange(place*4,place*4+4)
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][ids],atol=0,rtol=0)
            add(ids,old.spatial.enhanced(model,images[0].to(device)))
        rows,maps=collect()
        evaluate('replication',bank,train,rows,maps,heads)
        s.seal(OUT)
        s.verify(OUT)


if __name__=='__main__':
    main()
