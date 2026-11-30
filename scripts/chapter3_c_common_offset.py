"""Test a query-independent retrieval offset and audit matched seed-wise repairs."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_retrieval_student_controls as src

s,d = src.s,src.d
OUT = Path('logs/chapter3_c_common_offset_v1')


def fit(bank):
    rng = np.random.default_rng(42)
    offset = torch.nn.Parameter(torch.zeros(bank.shape[1],device='cuda'))
    opt = torch.optim.AdamW([offset],lr=.001,weight_decay=.0001)
    labels = torch.arange(len(bank),device='cuda')//4
    for _ in range(256):
        places = rng.choice(len(bank)//4,32,replace=False)
        ix = torch.as_tensor(4*places+rng.integers(4,size=32),device='cuda')
        scores = F.normalize(bank[ix]+offset,dim=1)@bank.T/.05
        scores = scores.scatter(1,ix[:,None],-torch.inf)
        positive = labels[ix,None]==labels[None,:]
        loss = (scores.logsumexp(1)-scores.masked_fill(~positive,-torch.inf).logsumexp(1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([offset],1.,error_if_nonfinite=True)
        opt.step()
    return offset.detach()


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>1100*1024**2
    torch.cuda.set_per_process_memory_fraction(.035)
    torch.backends.cuda.matmul.allow_tf32=False
    path=d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(d.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(src.OUT/'completed.json'),
        bank=s.sha(path),steps=256,seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    data=torch.load(path,mmap=True,weights_only=True)
    pool=torch.unique(torch.cat(data['batches'][:64])//4)
    train=pool[np.random.default_rng(42).permutation(len(pool))[:int(.6*len(pool))]]
    bank=data['values'][train[:,None]*4+torch.arange(4)].flatten(0,1).cuda()
    offset=fit(bank)
    del bank,data
    results={}
    for tag,values,q,g,truth,archived,_ in src.graph.public_banks():
        query=torch.from_numpy(values[q])
        desc=torch.cat((query,torch.cat([F.normalize(part.cuda()+offset,dim=1).cpu() for part in query.split(128)])),dim=0)
        best=torch.empty(len(desc),0,device='cuda')
        ids=torch.empty(len(desc),0,device='cuda',dtype=torch.long)
        for j in range(0,len(g),256):
            refs=torch.from_numpy(values[g[j:j+256]]).cuda()
            top=[(part.cuda()@refs.T).topk(min(10,len(refs))) for part in desc.split(256)]
            scores,indices=(torch.cat(items) for items in zip(*top))
            best,positions=torch.cat((best,scores),dim=1).topk(10)
            ids=torch.cat((ids,indices+j),dim=1).gather(1,positions)
        ref,shifted=ids.cpu().numpy().reshape(2,len(q),10)
        del query,desc,refs
        def hits(pred):
            return np.array([[np.isin(row[:k],gt).any() for k in (1,10)] for row,gt in zip(pred,truth)])
        base,common=hits(ref),hits(shifted)
        assert base[:,0].tolist()==archived
        with np.load(src.OUT/f'{tag}_hits.npz') as old:
            np.testing.assert_array_equal(base,old['base'])
            groups={m:np.stack([old[f'{m}_{seed}'] for seed in src.SEEDS]) for m in ('cross','early','mid')}
        stable={m:v.all(0)&~base for m,v in groups.items()}
        cross=stable['cross']
        either=np.concatenate([groups['early'],groups['mid']]).any(0)
        rows=dict(queries=len(q),stable_fixes={m:v.sum(0).tolist() for m,v in stable.items()},
                  cross_stable_losses=(~groups['cross'].any(0)&base).sum(0).tolist(),
                  cross_exclusive=(cross&~either).sum(0).tolist(),
                  common_correct=common.sum(0).tolist(),common_fixed=(common&~base).sum(0).tolist(),
                  common_lost=(base&~common).sum(0).tolist(),stable_cross_also_common=(common&cross).sum(0).tolist())
        results[tag]=rows
        np.savez_compressed(OUT/f'{tag}_queries.npz',base=base,common=common,**stable)
        print(tag,rows,flush=True)
    s.write(OUT/'summary.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
