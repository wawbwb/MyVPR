"""Paired local correspondence audit before BoQ pooling."""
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
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()
    cap = d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    rows = torch.unique(triples)
    places = torch.unique(rows//4)
    feats = {}
    for place,(imgs,_,meta) in zip(places.tolist(),d.loader(places,ds,labels)):
        views = rows[rows//4==place]%4
        ids = views+4*place
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],rtol=0,atol=0)
        _,last = cap(imgs[0,views].cuda())
        _,_,raw = model.neck((last,last,last))
        b = s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
        feature = (last+b).contiguous()
        torch.testing.assert_close(model.readout(feature).cpu(),bank['values'][ids],rtol=.001,atol=.00003)
        h,w = feature.shape[-2:]
        tokens = F.normalize(feature.flatten(2).transpose(1,2),dim=-1)
        for row,x in zip(ids.tolist(),tokens.cpu()):
            feats[row] = x
    cap.close()
    loc = torch.arange(h*w,device='cuda')
    cells = ((loc//w)*4//h)*4+(loc%w)*4//w
    def spread(ids):
        counts = torch.bincount(cells[ids],minlength=16).float()
        return counts.sum().square()/counts.square().sum()
    def measure(q,r):
        sim = q @ r.T
        dest = sim.argmax(1)
        matched = loc[sim.argmax(0)[dest]==loc]
        coverage = (spread(matched)+spread(dest[matched]))/2
        return [len(matched),float(coverage)]
    observations = []
    for q,p,n in triples.tolist():
        q = feats[q].cuda()
        observations.append([measure(q,feats[i].cuda()) for i in (p,n)])
    obs = np.array(observations)
    delta = obs[:,0]-obs[:,1]
    out = Path('logs/chapter3_c_preboq_mutual_audit_v1')
    out.mkdir(exist_ok=True)
    summary = dict(pairs=len(cases),grid=[h,w],mean_abs_gap=np.abs(gap[chosen]).reshape(2,-1).mean(1).tolist())
    for i,name in enumerate(['count','coverage']):
        groups = np.split(delta[:,i],2)
        summary[name] = [dict(wins=int((g>0).sum()),ties=int((g==0).sum()),losses=int((g<0).sum()),mean_delta=float(g.mean())) for g in groups]
    np.savez_compressed(out/'pairs.npz',triples=triples.numpy(),is_case=np.arange(len(chosen))<len(cases),base_gap=gap[chosen],local=obs)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
