"""Role-specific versus shared two-branch adapters on frozen retrieval descriptors."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_view_teacher as prior

s,graph=prior.s,prior.graph
OUT=Path('logs/chapter3_c_role_adapter_v1')


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(12288,16,bias=False)
        self.up=nn.Linear(16,12288,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.up(F.gelu(self.down(x)*x.shape[1]**.5))


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.left=Adapter()
        self.right=Adapter()

    def forward(self,x,role):
        if role=='shared':
            delta=(self.left(x)+self.right(x))*.5
        else:
            delta=(self.left if role=='query' else self.right)(x)
        return F.normalize(x+.15*delta/(1+delta.norm(dim=1,keepdim=True)),dim=1)


def fit(data):
    torch.manual_seed(42)
    initial=Pair()
    models=nn.ModuleDict({k:copy.deepcopy(initial) for k in ('shared','role')})
    opt=torch.optim.AdamW(models.parameters(),lr=.0005,weight_decay=.0001)
    for ids in data['batches'][:256]:
        views=ids.reshape(-1,4)
        assert torch.equal(views,views[:,:1]+torch.arange(4))
        q=views[:,:3].flatten()
        g=views[:,3]
        truth=torch.arange(len(g)).repeat_interleave(3)
        safe=torch.from_numpy(graph.distance_metres(data['coords'][q].numpy(),data['coords'][g].numpy())>=25.)
        safe[torch.arange(len(q)),truth]=False
        assert safe.any(1).all()
        opt.zero_grad(set_to_none=True)
        for name,model in models.items():
            a=model(data['values'][q],'shared' if name=='shared' else 'query')
            b=model(data['values'][g],'shared' if name=='shared' else 'gallery')
            sim=a@b.T
            margin=sim[torch.arange(len(q)),truth]-sim.masked_fill(~safe,-torch.inf).amax(1)
            loss=F.softplus((.05-margin)/.05).mean()
            if not loss.isfinite():
                raise ValueError('Nonfinite loss')
            loss.backward()
        opt.step()
    s.readout.atomic_save(OUT/'models.pt',models.state_dict())
    return models.eval()


@torch.inference_mode()
def evaluate(bank,models):
    tag,values,q,g,truth,archived,coords=bank
    x=torch.from_numpy(values)
    rows={}
    for arm in ('base','shared','role','swapped'):
        query,db=x[q],x[g]
        if arm!='base':
            model=models['shared' if arm=='shared' else 'role']
            modes={'shared':('shared','shared'),'role':('query','gallery'),'swapped':('gallery','query')}
            qr,gr=modes[arm]
            query=torch.cat([model(v,qr) for v in query.split(256)])
            db=torch.cat([model(v,gr) for v in db.split(256)])
        hits=[]
        for start in range(0,len(q),64):
            ix=q[start:start+64]
            gt=truth[start:start+len(ix)]
            sim=query[start:start+len(ix)]@db.T
            if coords is not None:
                safe=graph.distance_metres(coords[ix],coords[g])>=25.
                for i,p in enumerate(gt):
                    safe[i,p]=True
                sim.masked_fill_(~torch.from_numpy(safe),-torch.inf)
            hits.extend(j in p for j,p in zip(sim.argmax(1).tolist(),gt))
        rows[arm]=hits
        assert arm!='base' or hits==archived
        print(tag,arm,sum(hits),flush=True)
    def summary(r):
        return dict(counts={k:sum(v) for k,v in r.items()},
                    role_vs={k:s.exact_paired(v,r['role']) for k,v in r.items() if k!='role'})
    result={'all':summary(rows)}
    if tag.startswith('pitts'):
        ix=s.audit_query_subset()
        result['yaw']=summary({k:[v[i] for i in ix] for k,v in rows.items()})
    s.write(OUT/(tag+'.json'),dict(outcomes=rows,summary=result))
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    path=prior.metric.OUT/'training_bank.pt'
    digest=s.sha(path)
    assert digest==s.read(prior.metric.OUT/'training_bank.json')['sha256']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),training=digest,seed=42,steps=256,
                            views='first three query, fourth gallery',rank_per_branch=16),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    data=torch.load(path,weights_only=True,mmap=True)
    assert len(data['batches'])>=256
    models=fit(data)
    print('TRAINED',flush=True)
    results={}
    for bank in graph.public_banks():
        results[bank[0]]=evaluate(bank,models)
    bank=graph.gsv_bank()
    results[bank[0]]=evaluate(bank,models)
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
