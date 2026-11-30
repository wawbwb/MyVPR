"""Paired stage margins on fixed near-misses and equally hard correct queries."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d
from scripts import chapter3_c_intermediate_recall_gpu as cache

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
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = pool[np.random.default_rng(42).permutation(len(pool))]
    tr,hold = pool.tensor_split([int(.6*len(pool))])
    allp = torch.arange(len(bank['values'])//4)
    gallery = allp[~torch.isin(allp,tr)]
    qids = (hold[:,None]*4+torch.arange(3)).flatten()
    positive = torch.searchsorted(gallery,hold).repeat_interleave(3).cuda()
    db = bank['values'][gallery*4+3].cuda()
    scores = torch.cat([bank['values'][q].cuda() @ db.T for q in qids.split(32)])
    pos = scores.gather(1,positive[:,None])
    rank = 1+(scores>pos).sum(1)
    scores.scatter_(1,positive[:,None],-torch.inf)
    neg,indices = scores.max(1)
    gap = (pos.flatten()-neg).cpu().numpy()
    rank = rank.cpu().numpy()
    fails = np.flatnonzero((rank>1)&(rank<=10))
    rng = np.random.default_rng(421)
    fails = rng.permutation(fails)[:64]
    available = list(np.flatnonzero(rank==1))
    controls = []
    for i in fails:
        j = min(range(len(available)),key=lambda k:abs(gap[available[k]]+gap[i]))
        controls.append(available.pop(j))
    chosen = np.r_[fails,controls]
    triples = torch.stack((qids[chosen],gallery[positive.cpu()[chosen]]*4+3,gallery[indices.cpu()[chosen]]*4+3),1)
    del db,scores
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()
    cap = d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    rows = torch.unique(triples)
    places = torch.unique(rows//4)
    stages = {}
    print('cases and controls',len(fails),len(controls),'places to extract',len(places),flush=True)
    for place,(imgs,_,meta) in zip(places.tolist(),d.loader(places,ds,labels)):
        views = rows[rows//4==place]%4
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],rtol=0,atol=0)
        for v in views.tolist():
            layers,last = cap(imgs[0,v:v+1].cuda())
            _,_,raw = model.neck((last,last,last))
            budget = s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
            feat = {f'layer{k}_mean':F.normalize(t.mean((2,3)),dim=1) for k,t in layers.items()}
            for name,t in [('last',last),('last_raw',last+raw),('ab',last+budget)]:
                feat[name] = model.readout(t.contiguous())
            row = 4*place+v
            torch.testing.assert_close(feat['ab'].cpu()[0],bank['values'][row],rtol=.001,atol=.00003)
            for name,x in feat.items():
                stages.setdefault(name,{})[row] = x.cpu()[0]
    cap.close()
    out = Path('logs/chapter3_c_pair_stage_margin_v1')
    out.mkdir(exist_ok=True)
    records = dict(ids=triples.numpy(),ranks=rank[chosen],baseline_gap=gap[chosen],is_case=np.arange(len(chosen))<len(fails))
    summary = dict(queries=len(qids),gallery=len(gallery),eligible=int(((rank>1)&(rank<=10)).sum()),sample=len(fails),stages={})
    for name,table in stages.items():
        q,p,n = [torch.stack([table[int(row)] for row in col]).cuda() for col in triples.T]
        delta = (q*(p-n)).sum(1).cpu().numpy()
        if name=='ab':
            np.testing.assert_allclose(delta,gap[chosen],atol=3e-5)
        records[name] = delta
        summary['stages'][name] = [dict(positive=int((part>0).sum()),mean=float(part.mean())) for part in np.split(delta,2)]
    np.savez_compressed(out/'pairs.npz',**records)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
