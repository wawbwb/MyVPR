"""Place-level recurrence of baseline errors and held-view hard-negative transfer."""
import os
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_single_view_repeat_head as head
s=head.s
OUT=Path('logs/chapter3_c_recurring_rival_audit_v1')


def audit(places,top,hard,coords):
    wrong=top!=places[:,None]
    counts=wrong.sum(1)
    x,y=np.where(wrong)
    candidates=top[x,y]
    idx=np.full(top.shape,-1)
    idx[x,y]=np.arange(len(x))
    pairs=[]
    repeated=[]
    for i in np.flatnonzero(counts>=2):
        for a in np.flatnonzero(wrong[i]):
            for b in np.flatnonzero(wrong[i] & (np.arange(3)>a)):
                pairs.append((idx[i,a],idx[i,b]))
        ids,c=np.unique(top[i,wrong[i]],return_counts=True)
        for rival,num in zip(ids,c):
            if num>=2:
                repeated.append(dict(place=int(places[i]),rival=int(rival),views=np.where(top[i]==rival)[0].tolist()))
    pairs=np.array(pairs,dtype=int).reshape(-1,2)
    def collisions(vals):
        return int((vals[pairs[:,0]]==vals[pairs[:,1]]).sum())
    observed=collisions(candidates)
    # Condition on exact error slots, marginal popularity, view index and optionally coarse GPS.
    cells=np.floor(coords[x,y,:2]).astype(int)
    null={}
    for name,keys in [('view',y[:,None]),('view_geo',np.column_stack((y,cells)))]:
        blocks=[np.flatnonzero((keys==k).all(1)) for k in np.unique(keys,axis=0)]
        rng=np.random.default_rng(42)
        vals=[]
        for _ in range(6000):
            v=candidates.copy()
            for block in blocks:
                if len(block)>1:
                    v[block]=rng.permutation(v[block])
            if np.any(v==places[x]):
                continue
            vals.append(collisions(v))
        null[name]=dict(valid=len(vals),mean=float(np.mean(vals)),q95=float(np.quantile(vals,.95)),
                        p=(1+sum(v>=observed for v in vals))/(len(vals)+1))
    transfer={}
    for k in (1,5):
        hits=[int(top[i,j] in hard[i,np.arange(3)!=j,:k]) for i,j in zip(x,y)]
        transfer[str(k)]=dict(hits=sum(hits),total=len(hits))
    return dict(places=len(places),errors=len(x),affected=int((counts>0).sum()),
                places_by_error_count=np.bincount(counts,minlength=4).tolist(),eligible_pairs=len(pairs),
                observed_pairs=observed,repeated_places=len(repeated),repeated_error_views=sum(len(r['views']) for r in repeated),
                null=null,transfer=transfer),repeated


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.06)
    assert torch.cuda.mem_get_info()[0]>1800*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    path=head.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(head.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(path),draws=6000,seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank=torch.load(path,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    train=p[np.random.default_rng(42).permutation(len(p))][:int(.6*len(p))]
    full=torch.arange(len(bank['values'])//4)
    gal=full[~torch.isin(full,train)]
    refs=gal*4+3
    db=bank['values'][refs].cuda()
    old=np.load(head.OUT/'query_ranks.npz')
    top,hard,ranks=[],[],[]
    queries=(gal[:,None]*4+torch.arange(3)).flatten()
    for q in queries.split(64):
        scores=bank['values'][q].cuda()@db.T
        truth=torch.searchsorted(gal,q//4).cuda()[:,None]
        ranks.extend((1+(scores>scores.gather(1,truth)).sum(1)).cpu().tolist())
        top.extend(gal[scores.argmax(1).cpu()].tolist())
        scores.scatter_(1,truth,-torch.inf)
        hard.extend(gal[scores.topk(5).indices.cpu()].tolist())
    assert np.array_equal(old['base'],ranks)
    top=np.array(top).reshape(-1,3)
    hard=np.array(hard).reshape(-1,3,5)
    coords=bank['coords'][queries].reshape(len(gal),3,-1).numpy()
    mask=old['cal'].reshape(-1,3)
    assert (mask==mask[:,:1]).all()
    report={}
    cases={}
    for label,sel in [('cal',mask[:,0]),('test',~mask[:,0])]:
        report[label],cases[label]=audit(gal.numpy()[sel],top[sel],hard[sel],coords[sel])
    s.write(OUT/'summary.json',report)
    s.write(OUT/'repeated_pairs.json',cases)
    np.savez_compressed(OUT/'candidates.npz',gallery=gal.numpy(),cal=mask[:,0],top=top,hard=hard,coords=coords)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
