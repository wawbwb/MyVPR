"""Matched-displacement suppression of large native BoQ descriptor components."""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph

s=graph.shared
OUT=Path('logs/chapter3_c_descriptor_peaks_v1')
LENGTH=.12


def transform(x,arm,rotation):
    u=x.reshape(-1,64)@rotation if arm=='rotated' else x
    y=(u.sign()*u.abs().sqrt()).reshape_as(x)
    if arm=='rotated':
        y=(y.reshape(-1,64)@rotation.T).reshape_as(x)
    tangent=F.normalize(y-x*((x*y).sum(1,keepdim=True)/x.square().sum(1,keepdim=True)),dim=1)
    direction=-1 if arm=='emphasize' else 1
    z=F.normalize((1-LENGTH**2/2)*x+direction*LENGTH*(1-LENGTH**2/4)**.5*tangent,dim=1)
    assert float(((z-x).norm(dim=1)-LENGTH).abs().max())<2e-5
    return z


def evaluate(bank,rotation):
    tag,values,q,g,truth,archived,coords=bank
    x=torch.from_numpy(values)
    rows,margins,energy={},{},{}
    for arm in ('base','suppress','emphasize','rotated'):
        z=x if arm=='base' else torch.cat([transform(v,arm,rotation) for v in x.split(256)])
        db=z[g]
        energy[arm]=float(torch.cat([v.square().topk(123).values.sum(1) for v in db.split(128)]).mean())
        hits,delta=[],[]
        for start in range(0,len(q),64):
            ix=q[start:start+64]
            gt=truth[start:start+len(ix)]
            sim=z[ix]@db.T
            pos=torch.zeros_like(sim,dtype=torch.bool)
            for i,p in enumerate(gt):
                pos[i,p]=True
            safe=~pos
            if coords is not None:
                safe &= torch.from_numpy(graph.distance_metres(coords[ix],coords[g])>=25.)
            top=sim.masked_fill(~(safe|pos),-torch.inf).argmax(1)
            hits.extend(pos.gather(1,top[:,None]).flatten().tolist())
            gap=sim.masked_fill(~pos,-torch.inf).amax(1)-sim.masked_fill(~safe,-torch.inf).amax(1)
            delta.extend(gap.tolist())
        assert arm!='base' or hits==archived
        rows[arm]=hits
        margins[arm]=np.array(delta)
        print(tag,arm,sum(hits),flush=True)
    valid=np.isfinite(margins['base'])
    hard=valid & ~np.asarray(rows['base'])
    def summarize(r):
        return dict(counts={k:sum(v) for k,v in r.items()},suppress_vs={
            k:s.exact_paired(v,r['suppress']) for k,v in r.items() if k!='suppress'})
    result=dict(all=summarize(rows),top_one_percent_energy=energy,baseline_errors_with_gt=int(hard.sum()),
                margin_change_on_errors={k:float((v[hard]-margins['base'][hard]).mean()) for k,v in margins.items()})
    if tag.startswith('pitts'):
        ix=s.audit_query_subset()
        result['yaw']=summarize({k:[v[i] for i in ix] for k,v in rows.items()})
    s.write(OUT/(tag+'.json'),dict(outcomes=rows,result=result))
    np.savez_compressed(OUT/(tag+'_margin.npz'),**margins)
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),public=s.sha(graph.PUBLIC/'completed.json'),
                  gsv=s.sha(graph.GSV/'completed.json'),length=LENGTH,rotation_block=64,seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    rotation=torch.linalg.qr(torch.randn(64,64,generator=torch.Generator().manual_seed(42))).Q
    result={}
    for bank in itertools.chain(graph.public_banks(),(f() for f in [graph.gsv_bank])):
        result[bank[0]]=evaluate(bank,rotation)
    s.write(OUT/'comparison.json',result)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
