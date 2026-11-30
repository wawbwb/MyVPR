"""Packed four-bit gallery codes with frozen queries and matched codebook controls."""
import itertools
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
OUT=Path('logs/chapter3_c_gallery_quantization_v1')


def fit(x):
    # Use equal numbers of fixed-seed training rows for all codebooks.
    train=x[torch.randperm(len(x),generator=torch.Generator().manual_seed(42))[:4096]]
    shared=train.flatten()[::41].contiguous()[:,None]
    def lloyd(v):
        centers=torch.quantile(v,(torch.arange(16)+.5)/16,dim=0).T.contiguous()
        data=v.T.contiguous()
        for _ in range(12):
            edges=((centers[:,1:]+centers[:,:-1])*.5).contiguous()
            ids=torch.searchsorted(edges,data)
            count=torch.zeros_like(centers).scatter_add_(1,ids,torch.ones_like(data))
            total=torch.zeros_like(centers).scatter_add_(1,ids,data)
            centers=torch.where(count>0,total/count.clamp_min(1),centers)
        return centers
    channel=torch.cat([lloyd(block) for block in train.split(64,dim=1)])
    limit=torch.quantile(shared.abs(),.995)
    centers=lloyd(shared)[0]
    for _ in range(12):
        counts=torch.zeros(16,dtype=torch.float64)
        sums=torch.zeros_like(counts)
        edges=(centers[1:]+centers[:-1])*.5
        for part in train.split(64):
            vals=part.flatten()
            ids=torch.bucketize(vals,edges)
            counts+=torch.bincount(ids,minlength=16)
            sums+=torch.bincount(ids,weights=vals.double(),minlength=16)
        centers=torch.where(counts>0,sums/counts.clamp_min(1),centers).float()
    books=dict(uniform=torch.linspace(-limit,limit,16)[None],shared=centers[None],channel=channel)
    s.readout.atomic_save(OUT/'books.pt',books)
    return books


def pack(x,book):
    if len(book)==1:
        ids=torch.bucketize(x,(book[0,1:]+book[0,:-1])*.5)
    else:
        edges=((book[:,1:]+book[:,:-1])*.5).contiguous()
        ids=torch.searchsorted(edges,x.T.contiguous()).T
    ids=ids.byte()
    packed=(ids[:,::2]<<4)|ids[:,1::2]
    assert torch.equal(ids[:,::2],packed>>4) and torch.equal(ids[:,1::2],packed&15)
    return packed


def decode(code,book):
    ids=torch.stack((code>>4,code&15),dim=-1).flatten(1).long()
    return F.normalize(book.expand(ids.shape[1],-1).gather(1,ids.T).T.contiguous(),dim=1)


@torch.inference_mode()
def evaluate(bank,books):
    tag,values,q,g,truth,archived,coords=bank
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    x=torch.from_numpy(values)
    queries=x[q]
    rows={}
    storage={}
    for name in ('base',*books):
        path=folder/(name+'.bin')
        if name!='base':
            with path.with_suffix('.tmp').open('wb') as f:
                for ix in np.array_split(g,(len(g)+127)//128):
                    f.write(pack(x[ix],books[name]).numpy().tobytes())
            path.with_suffix('.tmp').replace(path)
            assert path.stat().st_size==len(g)*6144
            codes=np.memmap(path,mode='c',dtype=np.uint8,shape=(len(g),6144))
            storage[name]=dict(payload=path.stat().st_size,book=books[name].numel()*4,sha=s.sha(path))
        best=torch.full((len(q),),-torch.inf)
        ids=torch.full((len(q),),-1,dtype=torch.long)
        for start in range(0,len(g),256):
            ix=g[start:start+256]
            db=x[ix] if name=='base' else decode(torch.from_numpy(codes[start:start+len(ix)]),books[name])
            scores=queries@db.T
            if coords is not None:
                safe=graph.distance_metres(coords[q],coords[ix])>=25.
                for i,positive in enumerate(truth):
                    for p in positive:
                        if start<=p<start+len(ix):
                            safe[i,p-start]=True
                scores.masked_fill_(~torch.from_numpy(safe),-torch.inf)
            v,j=scores.max(1)
            take=v>best
            ids[take]=j[take]+start
            best=torch.maximum(best,v)
        row=[j in p for j,p in zip(ids.tolist(),truth)]
        if name=='base' and row!=archived:
            raise ValueError('Blocked search differs from archived A+B')
        rows[name]=row
        print(tag,name,sum(row),flush=True)
    def summary(r):
        return dict(counts={k:sum(v) for k,v in r.items()},
                    channel_vs={k:s.exact_paired(v,r['channel']) for k,v in r.items() if k!='channel'})
    result=dict(all=summary(rows),storage=storage)
    if tag.startswith('pitts'):
        subset=s.audit_query_subset()
        result['yaw']=summary({k:[v[i] for i in subset] for k,v in rows.items()})
    s.write(OUT/(tag+'.json'),dict(outcomes=rows,result=result))
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    path=prior.metric.OUT/'training_bank.pt'
    digest=s.sha(path)
    assert digest==s.read(prior.metric.OUT/'training_bank.json')['sha256']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),training=digest,seed=42,
                    bits=4,fit_rows=4096,iterations=12),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    books=fit(torch.load(path,weights_only=True,mmap=True)['values'])
    results={}
    for bank in itertools.chain(graph.public_banks(),(fn() for fn in [graph.gsv_bank])):
        results[bank[0]]=evaluate(bank,books)
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
