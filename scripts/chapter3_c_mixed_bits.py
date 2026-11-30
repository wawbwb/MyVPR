"""Equal-byte mixed-bit gallery quantization with reconstruction and retrieval controls."""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_gallery_quantization as old

s,graph=old.s,old.graph
OUT=Path('logs/chapter3_c_mixed_bits_v1')
GROUPS,WIDTH=48,256


def levels(limit,b):
    return torch.linspace(-limit,limit,1<<b)


def indices(x,table):
    return torch.bucketize(x.contiguous(),(table[1:]+table[:-1])*.5)


def pack(x,bits,limit):
    blocks=[]
    for b in (3,4,5):
        group=np.flatnonzero(bits==b)
        if not len(group):
            continue
        ids=indices(x.reshape(-1,GROUPS,WIDTH)[:,group],levels(limit,b)).numpy().astype(np.uint8)
        planes=(ids[...,None]>>np.arange(b,dtype=np.uint8))&1
        blocks.append(np.packbits(planes.reshape(len(x),-1),axis=1,bitorder='little'))
    return np.concatenate(blocks,axis=1)


def decode(code,bits,limit):
    y=torch.empty(len(code),GROUPS,WIDTH)
    offset=0
    for b in (3,4,5):
        group=np.flatnonzero(bits==b)
        if not len(group):
            continue
        size=len(group)*WIDTH*b//8
        planes=np.unpackbits(code[:,offset:offset+size],axis=1,bitorder='little').reshape(len(code),len(group),WIDTH,b)
        ids=(planes*(1<<np.arange(b,dtype=np.uint8))).sum(-1)
        y[:,group]=levels(limit,b)[torch.from_numpy(ids.astype(np.int64))]
        offset+=size
    assert offset==6144
    return y.flatten(1)


def assign(costs):
    slots=np.repeat([0,1,2],[12,24,12])
    rows,cols=linear_sum_assignment(costs[:,slots])
    bits=np.empty(GROUPS,dtype=np.uint8)
    bits[rows]=slots[cols]+3
    return bits


def fit(data,limit):
    x=data['values']
    refs=x[3::4].contiguous()
    qids=torch.arange(len(x)).reshape(-1,4)[:,:3].flatten()
    coords=data['coords'].numpy()
    table=levels(limit,4)
    base=table[indices(refs,table)]
    base_norm=base.norm(dim=1)
    positives=qids//4
    negatives=[]
    for ids in qids.split(64):
        scores=x[ids]@refs.T
        valid=graph.distance_metres(coords[ids],coords[3::4])>=25.
        valid[np.arange(len(ids)),ids.numpy()//4]=False
        assert valid.any(1).all()
        negatives.append(scores.masked_fill(~torch.from_numpy(valid),-torch.inf).argmax(1))
    negatives=torch.cat(negatives)
    pairs=(positives,negatives)
    recon,rank=[],[]
    # Replace exactly one group in the uniform 4-bit gallery at a time.
    for b in (3,4,5):
        t=levels(limit,b)
        alt=t[indices(refs,t)]
        recon.append((alt-refs).reshape(len(refs),GROUPS,WIDTH).square().mean((0,2)))
        diff=(alt-base).reshape(len(refs),GROUPS,WIDTH)
        norm=(base_norm[:,None].square()+(alt.square()-base.square()).reshape(len(refs),GROUPS,WIDTH).sum(2)).sqrt()
        costs=torch.zeros(GROUPS,dtype=torch.float64)
        for start in range(0,len(qids),64):
            q=x[qids[start:start+64]]
            sim=[]
            for pair in pairs:
                j=pair[start:start+len(q)]
                dot=(q*base[j]).sum(1,keepdim=True)
                sim.append((dot+(q.reshape(-1,GROUPS,WIDTH)*diff[j]).sum(2))/norm[j])
            costs+=F.softplus((.05-sim[0]+sim[1])/.05).double().sum(0)
        rank.append(costs/len(qids))
    rc=torch.stack(recon,1).numpy()
    mc=torch.stack(rank,1).numpy()
    bits=assign(mc)
    return dict(uniform=np.full(GROUPS,4,np.uint8),reconstruction=assign(rc),
                margin=bits,shuffled=np.random.default_rng(42).permutation(bits))


def sidecar(name,bits,limit):
    # Fixed 64-byte header: float32 range, one byte per group, reserved bytes.
    path=OUT/(name+'.header')
    path.write_bytes(np.array([limit],dtype='<f4').tobytes()+bits.tobytes()+bytes(12))
    header=path.read_bytes()
    assert len(header)==64
    return np.frombuffer(header[4:52],dtype='u1'),float(np.frombuffer(header[:4],dtype='<f4')[0])


def evaluate(bank,layouts,limit):
    tag,values,q,g,truth,archived,coords=bank
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    x=torch.from_numpy(values)
    queries=x[q]
    rows={'base':archived}
    for name,layout in layouts.items():
        bits,span=sidecar(name,layout,limit)
        path=folder/(name+'.bin')
        with path.with_suffix('.tmp').open('wb') as f:
            for start in range(0,len(g),128):
                v=x[g[start:start+128]]
                code=pack(v,bits,span)
                if start==0:
                    rec=decode(code,bits,span).reshape(len(v),GROUPS,WIDTH)
                    for b in np.unique(bits):
                        idx=np.flatnonzero(bits==b)
                        part=v.reshape(len(v),GROUPS,WIDTH)[:,idx]
                        lut=levels(span,int(b))
                        assert torch.equal(rec[:,idx],lut[indices(part,lut)])
                f.write(code.tobytes())
        path.with_suffix('.tmp').replace(path)
        assert path.stat().st_size==len(g)*6144
        codes=np.memmap(path,dtype=np.uint8,mode='r',shape=(len(g),6144))
        best=torch.full((len(q),),-torch.inf)
        ids=torch.full((len(q),),-1,dtype=torch.long)
        for j in range(0,len(g),256):
            ix=g[j:j+256]
            scores=queries@F.normalize(decode(codes[j:j+len(ix)],bits,span),dim=1).T
            if coords is not None:
                safe=graph.distance_metres(coords[q],coords[ix])>=25.
                for i,ps in enumerate(truth):
                    for p in ps:
                        if j<=p<j+len(ix):
                            safe[i,p-j]=True
                scores.masked_fill_(~torch.from_numpy(safe),-torch.inf)
            v,idx=scores.max(1)
            take=v>best
            ids[take]=idx[take]+j
            best=torch.maximum(v,best)
        row=[i in p for i,p in zip(ids.tolist(),truth)]
        if name=='uniform':
            assert row==s.read(old.OUT/(tag+'.json'))['outcomes']['uniform']
        rows[name]=row
        print(tag,name,sum(row),flush=True)
    def summary(r):
        return dict(counts={k:sum(v) for k,v in r.items()},
                    margin_vs={k:s.exact_paired(v,r['margin']) for k,v in r.items() if k!='margin'})
    result=dict(all=summary(rows),index_bytes=len(g)*6144+64)
    if tag.startswith('pitts'):
        ix=s.audit_query_subset()
        result['yaw']=summary({k:[v[i] for i in ix] for k,v in rows.items()})
    s.write(OUT/(tag+'.json'),dict(outcomes=rows,result=result))
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    parent=s.verify(old.OUT)
    path=old.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==parent['training']
    limit=float(torch.load(old.OUT/'books.pt',weights_only=True)['uniform'].max())
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),parent=s.sha(old.OUT/'completed.json'),
                       groups=GROUPS,slots=[12,24,12],limit=limit,seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    layouts=fit(torch.load(path,weights_only=True,mmap=True),limit)
    assert all(int(v.sum())==4*GROUPS for v in layouts.values())
    s.write(OUT/'layouts.json',{k:v.tolist() for k,v in layouts.items()})
    results={}
    for bank in itertools.chain(graph.public_banks(),(f() for f in [graph.gsv_bank])):
        results[bank[0]]=evaluate(bank,layouts,limit)
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
