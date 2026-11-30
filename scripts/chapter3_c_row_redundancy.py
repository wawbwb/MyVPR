"""Test single-image off-diagonal redundancy correction after BoQ's row projection."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
s = graph.shared
OUT = Path('logs/chapter3_c_row_redundancy_v1')
ARMS = ('base','offdiag','energy','permuted')
LENGTH = .12


def transform(x, arm, cols, perm):
    if arm == 'base':
        return x
    matrix = x.reshape(len(x),-1,cols)
    gram = matrix.transpose(1,2) @ matrix
    diagonal = torch.diag_embed(gram.diagonal(dim1=1,dim2=2))
    operator = diagonal if arm == 'energy' else gram-diagonal
    if arm == 'permuted':
        operator = operator[:,perm][:,:,perm]
    shift = -(matrix @ operator).flatten(1)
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
    results = {}
    for tag,values,q,g,truth,archived,_ in graph.public_banks():
        hits = {}
        for arm in ARMS:
            db = torch.empty((len(g),values.shape[1]),device='cuda')
            for start in range(0,len(g),128):
                part = torch.from_numpy(values[g[start:start+128]]).cuda()
                db[start:start+len(part)] = transform(part,arm,cols,perm)
            predictions = []
            for start in range(0,len(q),32):
                part = torch.from_numpy(values[q[start:start+32]]).cuda()
                scores = transform(part,arm,cols,perm) @ db.T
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
