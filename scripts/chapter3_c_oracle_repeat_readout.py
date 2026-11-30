"""Full-gallery multiview diagnostic with matched BoQ gains and query-excluded support."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_single_view_repeat_head as head
prev,s,freq,probe=head.prev,head.s,head.freq,head.probe
OUT=Path('logs/chapter3_c_oracle_repeat_readout_v1')


def gains(z,v,support,row,fold):
    quality=torch.minimum(*(probe.region_quality(z[v],z[j]) for j in support))
    rng=np.random.default_rng(71000+4*row+fold)
    tie=torch.as_tensor(rng.permutation(100),device=z.device)
    order=tie[quality[tie].argsort(stable=True)]
    w=torch.empty_like(quality)
    w[order]=torch.linspace(.75,1.25,100,device=z.device)
    return w,w[torch.as_tensor(rng.permutation(100),device=z.device)],quality>0


def extract(group,labels,ds,cap,model,bank):
    loader=DataLoader(Subset(ds,[labels[int(p)] for p in group]),batch_size=1,num_workers=2)
    result={k:[] for k in ('oracle','shuffle')}
    flags=[]
    for place,(imgs,_,meta) in zip(group.tolist(),loader):
        rows=slice(4*place,4*place+4)
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][rows],rtol=0,atol=0)
        _,last=cap(imgs[0].cuda())
        z=freq.regions(last)
        _,_,res=model.neck((last,last,last))
        enhanced=last+s.budget.allocate(last*(1-4e-6),res,torch.ones_like(res[:,0]))
        torch.testing.assert_close(model.readout(enhanced.contiguous()).cpu(),bank['values'][rows],rtol=.001,atol=.00003)
        for v in range(3):
            sup=[j for j in range(3) if j!=v]
            masks=[gains(z,a,sup,4*place+a,v) for a in (v,3)]
            flags.append(masks[0][2].cpu())
            for m,k in enumerate(result):
                w=torch.stack([b[m] for b in masks]).reshape(2,1,10,10)
                w=w.repeat_interleave(2,2).repeat_interleave(2,3)
                result[k].append(model.readout((enhanced[[v,3]]*w).contiguous()).cpu())
    return {k:torch.stack(val).reshape(len(group),3,2,-1) for k,val in result.items()},torch.stack(flags)


def rankfold(q,db):
    gallery=db.cuda()
    ids=torch.arange(len(db))
    return np.concatenate([prev.ranks(x.cuda()@gallery.T,t) for x,t in zip(q.split(64),ids.split(64))])


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12)
    assert torch.cuda.mem_get_info()[0]>3600*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.verify(head.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),prior=s.sha(head.OUT/'completed.json'),
                    min_gain=.75,max_gain=1.25,seed=71000),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    f=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(head.OUT/'contract.json')['bank']
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    train=p[:int(.6*len(p))]
    allp=torch.arange(len(bank['values'])//4)
    gal=allp[~torch.isin(allp,train)]
    ranks0=np.load(head.OUT/'query_ranks.npz')
    splits=ranks0['cal']
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(12,))
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(row)//4:label for batch,ids in zip(schedule,bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=freq.audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    chunks=[]
    for i,group in enumerate(gal.split(80)):
        path=OUT/f'shard_{i:02}.pt'
        if not path.exists():
            desc,flags=extract(group,labels,ds,cap,model,bank)
            prior=torch.load(head.OUT/path.name,mmap=True,weights_only=True)
            assert torch.equal(flags,prior['y'])
            s.readout.atomic_save(path,desc)
        chunks.append(torch.load(path,mmap=True,weights_only=True))
        print('shard',i+1,flush=True)
    cap.close()
    base=bank['values'][(4*gal[:,None]+torch.arange(4)).flatten()].reshape(len(gal),4,-1)
    ranks={k:ranks0[k] for k in ('base','true')}
    assert np.array_equal(np.stack([rankfold(base[:,i],base[:,3]) for i in range(3)],1).flatten(),ranks['base'])
    for k in ('oracle','shuffle'):
        a=torch.cat([c[k] for c in chunks])
        for mode in ('both','query'):
            ranks[k+'_'+mode]=np.stack([rankfold(a[:,i,0],a[:,i,1] if mode=='both' else base[:,3])
                                        for i in range(3)],1).flatten()
        del a
    report={}
    for name,sel in [('cal',splits),('test',~splits)]:
        old=ranks['base'][sel]
        out={k:prev.metrics(old,r[sel]) for k,r in ranks.items()}
        for mode in ('both','query'):
            real=ranks['oracle_'+mode][sel]
            for comp in ('base','shuffle_'+mode,'true'):
                out[mode+'_vs_'+comp+'_ci_pp']={str(k):freq.interval((real<=k).astype(float)-(ranks[comp][sel]<=k))
                                                 for k in (1,10)}
        report[name]=out
    s.write(OUT/'comparison.json',report)
    np.savez_compressed(OUT/'ranks.npz',cal=splits,**ranks)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
