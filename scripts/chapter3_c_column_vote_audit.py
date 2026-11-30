"""Column margin decomposition and fixed single-image column normalization controls."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d

@torch.inference_mode()
def main():
    os.chdir(ROOT)
    s = d.s
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path) == s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    source = Path('logs/chapter3_c_radial_direction_v1')
    archived = np.load(source/'ranks.npz')
    query = torch.from_numpy(archived['query'])
    gallery = torch.from_numpy(archived['gallery'])*4+3
    refs = bank['values'][gallery].cuda()
    gaps = []
    for offset,part in enumerate(query.split(32)):
        scores = bank['values'][part].cuda() @ refs.T
        pos = torch.as_tensor(archived['target'][offset*32:offset*32+len(part)],device='cuda')[:,None]
        best = scores.gather(1,pos)
        ranks = 1+(scores>best).sum(1)
        np.testing.assert_array_equal(ranks.cpu(),archived['ab'][offset*32:offset*32+len(part)])
        scores.scatter_(1,pos,-torch.inf)
        rival,idx = scores.max(1)
        np.testing.assert_array_equal(idx.cpu(),archived['rival'][offset*32:offset*32+len(part)])
        gaps.extend((best[:,0]-rival).tolist())
    del refs,scores
    gap = np.asarray(gaps)
    cases = np.flatnonzero((archived['ab']>1)&(archived['ab']<=10))
    available = list(np.flatnonzero(archived['ab']==1))
    controls = []
    for i in cases:
        controls.append(available.pop(min(range(len(available)),key=lambda k:abs(gap[available[k]]+gap[i]))))
    chosen = np.r_[cases,controls]
    triples = torch.stack((query[chosen],gallery[archived['target'][chosen]],gallery[archived['rival'][chosen]]),1)
    previous = np.load('logs/chapter3_c_preboq_mutual_audit_v1/pairs.npz')
    np.testing.assert_array_equal(triples,previous['triples'])
    q,p,n = [bank['values'][idx].cuda().reshape(-1,384,32) for idx in triples.T]
    contributions = (q*(p-n)).sum(1)
    error = (contributions.sum(1).cpu()-torch.from_numpy(gap[chosen])).abs().max().item()
    assert error < 1e-5
    votes = (contributions>0).sum(1)
    summary = dict(max_error=error)
    for label,v,c in zip(('near','correct'),votes.chunk(2),contributions.chunk(2)):
        summary[label] = dict(majority=int((v>16).sum()),tie=int((v==16).sum()),minority=int((v<16).sum()),
                              median_positive_columns=int(v.median()),
                              reversed_without_largest=int((c.sum(1)*(c.sum(1)-c.gather(1,c.abs().argmax(1,keepdim=True))[:,0])<0).sum()))
    def transform(values,power):
        x = values.reshape(-1,384,32)
        return F.normalize((x/x.norm(dim=1,keepdim=True).clamp_min(1e-12).pow(power)).flatten(1))
    records = dict(triples=triples.numpy(),contributions=contributions.cpu().numpy(),query=query.numpy())
    for power in (0.0,0.5,1.0):
        refs = transform(bank['values'][gallery].cuda(),power)
        ranks = []
        for offset,part in enumerate(query.split(32)):
            sim = transform(bank['values'][part].cuda(),power) @ refs.T
            pos = torch.as_tensor(archived['target'][offset*32:offset*32+len(part)],device='cuda')[:,None]
            ranks.extend((1+(sim>sim.gather(1,pos)).sum(1)).tolist())
        r = np.array(ranks)
        base = archived['ab']
        if power==0:
            np.testing.assert_array_equal(r,base)
        records[str(power)] = r
        summary[str(power)] = {str(k):dict(correct=int((r<=k).sum()),fixed=int(((r<=k)&(base>k)).sum()),lost=int(((r>k)&(base<=k)).sum())) for k in (1,10)}
    out = Path('logs/chapter3_c_column_vote_audit_v1')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'pairs_and_ranks.npz',**records)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
