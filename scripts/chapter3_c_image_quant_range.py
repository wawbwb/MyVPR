"""Select a symmetric 4-bit clipping range per reference, with scale-free cosine decoding."""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_gallery_quantization as old

s,graph=old.s,old.graph
OUT=Path('logs/chapter3_c_image_quant_range_v1')
MULT=(.65,.8,1.,1.25,1.55,1.9)


def unpack(code):
    ids=torch.stack((code>>4,code&15),dim=-1).flatten(1)
    return F.normalize(ids.float()*2-15,dim=1)


def objective(x,tables):
    sims=[]
    for table in tables:
        rec=unpack(old.pack(x,table))
        sims.append((x*rec).sum(1))
    return torch.stack(sims,1)


def evaluate(bank,tables,global_idx):
    tag,values,q,g,truth,archived,coords=bank
    x=torch.from_numpy(values)
    queries=x[q]
    sim=torch.cat([objective(x[idx],tables) for idx in np.array_split(g,(len(g)+127)//128)])
    best=sim.argmax(1)
    assignments={'original':torch.full_like(best,2),'global_fit':torch.full_like(best,global_idx),
                 'per_image':best,'shuffled':best[np.random.default_rng(42).permutation(len(best))]}
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    rows={'base':archived}
    fidelity={}
    for name,idx in assignments.items():
        fidelity[name]=float(sim.gather(1,idx[:,None]).mean())
        path=folder/(name+'.bin')
        with path.with_suffix('.tmp').open('wb') as f:
            for j in range(0,len(g),128):
                part=x[g[j:j+128]]
                choice=idx[j:j+len(part)]
                code=torch.empty(len(part),6144,dtype=torch.uint8)
                for k in choice.unique().tolist():
                    mask=choice==k
                    code[mask]=old.pack(part[mask],tables[k])
                f.write(code.numpy().tobytes())
        path.with_suffix('.tmp').replace(path)
        assert path.stat().st_size==len(g)*6144
        packed=np.memmap(path,dtype='u1',mode='c',shape=(len(g),6144))
        scores=torch.full((len(q),),-torch.inf)
        ids=torch.full((len(q),),-1,dtype=torch.long)
        for j in range(0,len(g),256):
            ix=g[j:j+256]
            db=unpack(torch.from_numpy(packed[j:j+len(ix)]))
            v=queries@db.T
            if coords is not None:
                allowed=graph.distance_metres(coords[q],coords[ix])>=25.
                for i,pos in enumerate(truth):
                    for p in pos:
                        if j<=p<j+len(ix):
                            allowed[i,p-j]=True
                v.masked_fill_(~torch.from_numpy(allowed),-torch.inf)
            val,ind=v.max(1)
            take=val>scores
            ids[take]=ind[take]+j
            scores=torch.maximum(scores,val)
        row=[i in p for i,p in zip(ids.tolist(),truth)]
        if name=='original':
            assert row==s.read(old.OUT/(tag+'.json'))['outcomes']['uniform']
        rows[name]=row
        print(tag,name,sum(row),flush=True)
    def summary(r):
        return dict(counts={k:sum(v) for k,v in r.items()},per_image_vs={
            k:s.exact_paired(v,r['per_image']) for k,v in r.items() if k!='per_image'})
    result=dict(all=summary(rows),cosine=fidelity,histogram=best.bincount(minlength=len(MULT)).tolist(),
                payload=len(g)*6144)
    if tag.startswith('pitts'):
        subset=s.audit_query_subset()
        result['yaw']=summary({k:[v[i] for i in subset] for k,v in rows.items()})
    s.write(OUT/(tag+'.json'),dict(outcomes=rows,result=result))
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    parent=s.verify(old.OUT)
    path=old.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==parent['training']
    book=torch.load(old.OUT/'books.pt',weights_only=True)['uniform']
    tables=[book*m for m in MULT]
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),parent=s.sha(old.OUT/'completed.json'),
                       mult=list(MULT),objective='reconstructed unit vector cosine',seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    x=torch.load(path,mmap=True,weights_only=True)['values']
    sample=torch.randperm(len(x),generator=torch.Generator().manual_seed(42))[:4096]
    train=torch.cat([objective(x[idx],tables) for idx in sample.split(128)]).mean(0)
    global_idx=int(train.argmax())
    s.write(OUT/'fit.json',dict(train=train.tolist(),global_index=global_idx))
    results={}
    for bank in itertools.chain(graph.public_banks(),(f() for f in [graph.gsv_bank])):
        results[bank[0]]=evaluate(bank,tables,global_idx)
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
