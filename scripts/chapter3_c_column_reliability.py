"""Predict BoQ column reliability from single-image statistics using training-place pairs."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts import chapter3_c_depth_residual_factorial as d
s = graph.shared
OUT = Path('logs/chapter3_c_column_reliability_v1')
ARMS = ('base','energy','prior','predicted','permuted')
LENGTH = .12


def features(x,cols):
    m = x.reshape(len(x),-1,cols)
    energy = m.square().sum(1).clamp_min(1e-12)
    return torch.stack((energy.log(),m.abs().amax(1)/energy.sqrt(),
                        m.abs().mean(1)/energy.sqrt()),dim=-1)


def observations(bank,places,cols):
    # Per column, measure angular agreement with a second view minus agreement
    # with the strongest other-place reference selected by the full descriptor.
    values = bank['values'][places[:,None]*4+torch.arange(4)].cuda()
    desc = values.flatten(0,1)
    ids = torch.arange(len(desc),device='cuda')
    rivals = []
    for part in ids.split(64):
        sim = desc[part] @ desc.T
        sim.masked_fill_(part[:,None]//4 == ids[None,:]//4,-torch.inf)
        rivals.append(sim.argmax(1))
    matrix = F.normalize(desc.reshape(len(desc),-1,cols),dim=1)
    positive = (matrix.reshape(len(places),4,-1,cols).sum(1).repeat_interleave(4,dim=0)-matrix)/3
    target = (matrix*(positive-matrix[torch.cat(rivals)])).sum(1)
    return features(desc,cols),target


def fit(x,y):
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-6)
    z = ((x-mean)/scale).transpose(0,1)
    prior = y.mean(0)
    cov = z.transpose(1,2) @ z / len(x)
    cross = z.transpose(1,2) @ (y-prior).T[:,:,None] / len(x)
    coef = torch.linalg.solve(cov+.1*torch.eye(x.size(2),device='cuda'),cross).squeeze(-1)
    return prior,mean,scale,coef


def predict(x,params):
    prior,mean,scale,coef = params
    return prior+(((x-mean)/scale)*coef).sum(-1)


def transform(x, arm, cols, perm, params):
    if arm == 'base':
        return x
    matrix = x.reshape(len(x),-1,cols)
    if arm == 'energy':
        weight = -matrix.square().sum(1)
    elif arm == 'prior':
        weight = params[0]
    else:
        weight = predict(features(x,cols),params)
        if arm == 'permuted':
            weight = weight[:,perm]
    shift = (matrix*weight.reshape(-1,1,cols)).flatten(1)
    tangent = F.normalize(shift-x*(x*shift).sum(1,keepdim=True)/x.square().sum(1,keepdim=True),dim=1)
    result = F.normalize((1-LENGTH**2/2)*x+LENGTH*(1-LENGTH**2/4)**.5*tangent,dim=1)
    assert ((result-x).norm(dim=1)-LENGTH).abs().max() < 3e-5
    return result


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    cols = model.visual.aggregator.fc.out_features
    del model
    perm = torch.randperm(cols,generator=torch.Generator().manual_seed(42)).cuda()
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),length=LENGTH,columns=cols,arms=list(ARMS),seed=42),True)
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path) == s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = pool[np.random.default_rng(42).permutation(len(pool))]
    tr,hold = pool.tensor_split([int(.6*len(pool))])
    x,y = observations(bank,tr,cols)
    params = fit(x,y)
    xh,yh = observations(bank,hold,cols)
    prior = params[0]
    pred = predict(xh,params)
    report = dict(train_places=len(tr),hold_places=len(hold),columns=cols,
                  prior_rank_correlation=float(torch.corrcoef(torch.stack([prior.argsort().argsort(),yh.mean(0).argsort().argsort()]).float())[0,1]),
                  held_mse_prior=float((yh-prior).square().mean()),held_mse_predictor=float((yh-pred).square().mean()))
    print('holdout',report,flush=True)
    results = {'training_place_audit':report}
    del x,y,xh,yh,pred,bank
    for tag,values,q,g,truth,archived,_ in graph.public_banks():
        hits = {}
        for arm in ARMS:
            db = torch.empty((len(g),values.shape[1]),device='cuda')
            for start in range(0,len(g),128):
                part = torch.from_numpy(values[g[start:start+128]]).cuda()
                db[start:start+len(part)] = transform(part,arm,cols,perm,params)
            predictions = []
            for start in range(0,len(q),32):
                part = torch.from_numpy(values[q[start:start+32]]).cuda()
                scores = transform(part,arm,cols,perm,params) @ db.T
                predictions.extend(scores.topk(10).indices.cpu().numpy())
            hits[arm] = np.array([[np.isin(pred[:k],gt).any() for k in (1,10)] for pred,gt in zip(predictions,truth)])
            del db
        assert hits['base'][:,0].tolist() == archived
        report = {}
        for arm,h in hits.items():
            report[arm] = dict(correct=h.sum(0).tolist(),fixed=(h & ~hits['base']).sum(0).tolist(),lost=(~h & hits['base']).sum(0).tolist())
        results[tag] = dict(queries=len(q),arms=report)
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        print(tag,results[tag],flush=True)
    s.write(OUT/'summary.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__ == '__main__':
    main()
