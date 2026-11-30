"""Test local correspondence coverage as the assignment of cross-view teacher weights."""
import copy
import itertools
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
OUT=Path('logs/chapter3_c_overlap_teacher_v1')
PREVIOUS=prior.OUT
TEMP=.05
ARMS=('cross','weighted','shuffled')


def coverage(data):
    cache=prior.metric.CACHE
    cfg=s.read(cache/'contract.json')
    schedule=cfg['train_schedule']
    assert cfg['width']==64
    tables=torch.full((len(data['labels'])//4,4,4),float('nan'))
    for step,ids in enumerate(data['batches'][:prior.STEPS]):
        row=torch.load(cache/'training_cache'/f'{step:04d}.pt',weights_only=True,mmap=True)
        assert row['labels'].tolist()==np.repeat(schedule[step],4).tolist()
        torch.testing.assert_close(row['base'],data['values'][ids],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(row['coords'],data['coords'][ids],atol=0,rtol=0)
        assert row['local'].shape==(len(ids),228353)
        grid=row['local'][:,:400*64].reshape(-1,20,20,64).permute(0,3,1,2)
        tokens=F.normalize(F.avg_pool2d(grid,2).flatten(2).transpose(1,2),dim=-1).reshape(-1,4,100,64)
        groups=ids.reshape(-1,4)[:,0]//4
        assert torch.equal(ids.reshape(-1,4),4*groups[:,None]+torch.arange(4))
        for a,b in itertools.combinations(range(4),2):
            sim=tokens[:,a]@tokens[:,b].transpose(1,2)
            best=sim.argmax(2)
            mutual=sim.argmax(1).gather(1,best)==torch.arange(100)
            frac=mutual.float().mean(1)
            old=tables[groups,a,b]
            known=old.isfinite()
            torch.testing.assert_close(old[known],frac[known])
            tables[groups,a,b]=tables[groups,b,a]=frac
    mask=~torch.eye(4,dtype=torch.bool)
    cov=tables[:,mask].reshape(-1,4,3)
    assert cov.isfinite().all()
    weights=(cov/TEMP).softmax(-1)
    shift=torch.randint(1,3,weights.shape[:2],generator=torch.Generator().manual_seed(42))
    shuffled=weights.gather(2,(torch.arange(3)+shift[:,:,None])%3)
    torch.testing.assert_close(weights.sort().values,shuffled.sort().values)
    s.write(OUT/'coverage.json',dict(places=len(weights),mean_coverage=float(cov.mean()),
            mean_largest_weight=float(weights.amax(-1).mean()),mean_smallest_weight=float(weights.amin(-1).mean()),
            mean_assignment_change=float((weights-shuffled).abs().mean())))
    s.readout.atomic_save(OUT/'weights.pt',dict(coverage=cov,weighted=weights,shuffled=shuffled))
    return weights,shuffled


def fit(data,weights,shuffled):
    torch.manual_seed(prior.SEED)
    init=prior.Head()
    heads=nn.ModuleDict({k:copy.deepcopy(init) for k in ARMS})
    opt=torch.optim.AdamW(heads.parameters(),lr=.0005,weight_decay=.0001)
    for step in range(prior.STEPS):
        ids=data['batches'][step]
        x=data['values'][ids]
        labels=data['labels'][ids]
        pos=(labels[:,None]==labels[None,:]) & ~torch.eye(len(ids),dtype=torch.bool)
        assert (pos.sum(1)==3).all()
        neg=(labels[:,None]!=labels[None,:]) & torch.from_numpy(graph.distance_metres(
            data['coords'][ids].numpy(),data['coords'][ids].numpy())>=25.)
        assert neg.any(1).all()
        teachers=x[pos.nonzero()[:,1]].reshape(len(x),3,-1)
        targets={'cross':F.normalize(pos.float()@x,dim=1)}
        for k,w in [('weighted',weights),('shuffled',shuffled)]:
            targets[k]=F.normalize((w[ids//4,ids%4,:,None]*teachers).sum(1),dim=1)
        opt.zero_grad(set_to_none=True)
        for k,head in heads.items():
            pred=head(x)
            score=pred@pred.T
            margin=score.masked_fill(~pos,torch.inf).amin(1)-score.masked_fill(~neg,-torch.inf).amax(1)
            loss=F.softplus((.05-margin)/.05).mean()+(1-(pred*targets[k]).sum(1)).mean()
            if not loss.isfinite():
                raise ValueError('Nonfinite loss')
            loss.backward()
        opt.step()
    reference=torch.load(PREVIOUS/'heads.pt',weights_only=True)
    for k,v in heads['cross'].state_dict().items():
        torch.testing.assert_close(v,reference['cross.'+k],rtol=0,atol=0)
    s.readout.atomic_save(OUT/'heads.pt',heads.state_dict())
    return heads.eval()


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    src=prior.metric.OUT/'training_bank.pt'
    contract=s.verify(PREVIOUS)
    assert s.sha(src)==contract['training']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),parent=s.sha(PREVIOUS/'completed.json'),
            cache=s.sha(prior.metric.CACHE/'contract.json'),temp=TEMP,seed=42,grid=10),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    data=torch.load(src,weights_only=True,mmap=True)
    weights,shuffled=coverage(data)
    print('COVERAGE',s.read(OUT/'coverage.json'),flush=True)
    heads=fit(data,weights,shuffled)
    print('Equal teacher checkpoint reproduced',flush=True)
    prior.OUT,prior.ARMS=OUT,ARMS
    results={}
    for bank in itertools.chain(graph.public_banks(),(f() for f in [graph.gsv_bank])):
        tag=bank[0]
        prior.evaluate(bank,heads)
        rows=s.read(OUT/(tag+'.json'))['outcomes']
        old=s.read(PREVIOUS/(tag+'.json'))['outcomes']
        assert rows['cross']==old['cross'] and rows['base']==old['base']
        rows['rank']=old['rank']
        groups={'all':rows}
        if tag.startswith('pitts'):
            ix=s.audit_query_subset()
            groups['yaw']={k:[v[i] for i in ix] for k,v in rows.items()}
        results[tag]={g:dict(counts={k:sum(v) for k,v in r.items()},weighted_vs={
            k:s.exact_paired(v,r['weighted']) for k,v in r.items() if k!='weighted'}) for g,r in groups.items()}
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
