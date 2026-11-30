"""Single-image residual descriptor heads under matched retrieval and teacher losses."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts import chapter3_c_metric_projection as metric

s = graph.shared
OUT = Path('logs/chapter3_c_view_teacher_v1')
ARMS = ('rank','self','cross')
STEPS, SEED = 256, 42


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(12288,32,bias=False)
        self.up = nn.Linear(32,12288,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        delta = self.up(F.gelu(self.down(x)*x.shape[1]**.5))
        norm = delta.norm(dim=1,keepdim=True)
        return F.normalize(x+.15*delta/(1+norm),dim=1)


def fit(data):
    torch.manual_seed(SEED)
    initial = Head()
    heads = nn.ModuleDict({k:copy.deepcopy(initial) for k in ARMS})
    optimizer = torch.optim.AdamW(heads.parameters(),lr=.0005,weight_decay=.0001)
    values = data['values']
    labels = data['labels']
    assert torch.equal(labels,torch.arange(len(labels)//4).repeat_interleave(4))
    for step in range(STEPS):
        ids = data['batches'][step]
        x = values[ids]
        places = labels[ids]
        same = places[:,None]==places[None,:]
        positive = same & ~torch.eye(len(x),dtype=torch.bool)
        assert (positive.sum(1)==3).all()
        negative = (~same) & torch.from_numpy(graph.distance_metres(data['coords'][ids].numpy(),
                                          data['coords'][ids].numpy())>=25)
        assert negative.any(1).all()
        target = F.normalize(positive.float()@x,dim=1)
        optimizer.zero_grad(set_to_none=True)
        for name,head in heads.items():
            pred = head(x)
            score = pred@pred.T
            margin = score.masked_fill(~positive,torch.inf).amin(1)-score.masked_fill(~negative,-torch.inf).amax(1)
            loss = F.softplus((.05-margin)/.05).mean()
            if name!='rank':
                teacher = x if name=='self' else target
                loss = loss+(1-(pred*teacher).sum(1)).mean()
            if not loss.isfinite():
                raise ValueError('Nonfinite loss')
            loss.backward()
        optimizer.step()
    s.readout.atomic_save(OUT/'heads.pt',heads.state_dict())
    return heads.eval()


@torch.inference_mode()
def evaluate(bank,heads):
    tag,values,q,g,truth,archived,coords = bank
    x = torch.from_numpy(values)
    outcomes = {}
    for name in ('base',*ARMS):
        transformed = x if name=='base' else torch.cat([heads[name](v) for v in x.split(256)])
        db = transformed[g]
        row = []
        for start in range(0,len(q),64):
            ix = q[start:start+64]
            gt = truth[start:start+len(ix)]
            sims = transformed[ix]@db.T
            if coords is not None:
                safe = graph.distance_metres(coords[ix],coords[g])>=25.
                for i,ids in enumerate(gt):
                    safe[i,ids] = True
                sims.masked_fill_(~torch.from_numpy(safe),-torch.inf)
            top = sims.argmax(1).tolist()
            row.extend(j in pos for j,pos in zip(top,gt))
        outcomes[name]=row
        if name=='base' and row!=archived:
            raise ValueError(f'Baseline differs on {tag}: {sum(a!=b for a,b in zip(row,archived))}')
        print(tag,name,sum(row),flush=True)
    def summary(rows):
        return dict(counts={k:sum(v) for k,v in rows.items()},
                    cross_vs={k:s.exact_paired(v,rows['cross']) for k,v in rows.items() if k!='cross'})
    result = dict(all=summary(outcomes))
    if tag.startswith('pitts'):
        ix=s.audit_query_subset()
        result['yaw']=summary({k:[v[i] for i in ix] for k,v in outcomes.items()})
    s.write(OUT/(tag+'.json'),dict(outcomes=outcomes,summary=result))
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    source=metric.OUT/'training_bank.pt'
    digest=s.sha(source)
    assert digest==s.read(metric.OUT/'training_bank.json')['sha256']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),training=digest,steps=STEPS,seed=SEED,
                             width=32,cap=.15,teacher_weight=1.,arms=list(ARMS)),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    data=torch.load(source,map_location='cpu',weights_only=True,mmap=True)
    heads=fit(data)
    print('TRAINED',flush=True)
    results={}
    for bank in graph.public_banks():
        results[bank[0]]=evaluate(bank,heads)
    bank=graph.gsv_bank()
    results[bank[0]]=evaluate(bank,heads)
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
