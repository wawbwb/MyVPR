"""Equal-area pre-BoQ occlusion audit on dual-block near misses."""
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
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = pool[np.random.default_rng(42).permutation(len(pool))]
    tr,hold = pool.tensor_split([int(.6*len(pool))])
    allp = torch.arange(len(bank['values'])//4)
    gallery = allp[~torch.isin(allp,tr)]
    test = gallery[~torch.isin(gallery,hold)]
    qids = (test[:,None]*4+torch.arange(3)).flatten()
    refids = gallery*4+3
    positive = torch.searchsorted(gallery,test).repeat_interleave(3)
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()
    cap = d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    agg = model.visual.aggregator
    prev = np.load('logs/chapter3_c_boq_cross_terms_v1/ranks.npz')
    refs = bank['values'][refids].cuda()
    jobs = {}
    for group in ('main','replicate'):
        ranks = prev[group+'_base']
        gaps = prev[group+'_gaps']
        margin = gaps.sum(1)
        cases = np.flatnonzero((ranks>1)&(ranks<=10)&(gaps[:,0]<0)&(gaps[:,1]<0))
        available = list(np.flatnonzero(ranks==1))
        for case in cases:
            control = available.pop(min(range(len(available)),key=lambda k:abs(margin[available[k]]+margin[case])))
            for idx,kind in ((case,'case'),(control,'control')):
                row = int(prev[group+'_query'][idx])
                jobs[row]=(group+'_'+kind,int(prev[group+'_rival'][idx]),int(ranks[idx]),float(margin[idx]))
    def read(feature):
        x = agg.proj_c(s.context.native_feature_layout(feature.contiguous()))
        x = agg.norm_input(x.flatten(2).transpose(1,2))
        x,a,_ = agg.boqs[0](x)
        _,b,_ = agg.boqs[1](x)
        desc = F.normalize(agg.fc(torch.cat((a,b),1).transpose(1,2)).flatten(1))
        return desc,F.normalize(a.flatten(1)),F.normalize(b.flatten(1))
    places = torch.tensor(sorted({row//4 for row in jobs}))
    observations = []
    for place,(imgs,_,meta) in zip(places.tolist(),d.loader(places,ds,labels)):
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],rtol=0,atol=0)
        target = int(torch.searchsorted(gallery,place))
        for view in range(3):
            row = place*4+view
            if row not in jobs:
                continue
            group,rival,rank,gap = jobs[row]
            _,last = cap(imgs[0,view:view+1].cuda())
            _,_,raw = model.neck((last,last,last))
            f = last+s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
            h,w = f.shape[-2:]
            assert h%4==0 and w%4==0
            masks = f.repeat(16,1,1,1)
            mean = f.mean((2,3),keepdim=True)
            for i in range(16):
                y,x = divmod(i,4)
                masks[i,:,y*h//4:(y+1)*h//4,x*w//4:(x+1)*w//4] = mean[0]
            desc,a,b = read(f)
            torch.testing.assert_close(desc.cpu()[0],bank['values'][row],rtol=.001,atol=.00003)
            masked,ma,mb = (torch.cat(parts) for parts in zip(*(read(chunk) for chunk in masks.split(4))))
            impact = torch.stack([(1-(m*v).sum(1)) for m,v in ((ma,a),(mb,b))])
            # Minimize the worse of the two ranks, breaking ties by summed rank.
            order = impact.argsort(1,descending=True).argsort(1)
            selected = int((32*order.max(0).values+order.sum(0)).argmin())
            scores = torch.cat((desc,masked)) @ refs.T
            rr = 1+(scores>scores[:,target:target+1]).sum(1)
            gaps = scores[:,target]-scores[:,rival]
            assert int(rr[0])==rank and abs(float(gaps[0])-gap)<2e-6
            observations.append(dict(row=row,group=group,chosen=selected,rank=rr.tolist(),gap=gaps.tolist(),impact=impact.tolist()))
    cap.close()
    summary = {}
    for group in sorted({o['group'] for o in observations}):
        data = [o for o in observations if o['group']==group]
        rr = np.array([o['rank'] for o in data])[:,1:]
        gaps = np.array([o['gap'] for o in data])
        ix = np.arange(len(data)),np.array([o['chosen'] for o in data])
        diff = gaps[:,1:]-gaps[:,:1]
        summary[group] = dict(n=len(data),top1=int((rr[ix]==1).sum()),uniform_expected_top1=float((rr==1).sum()/16),
            margin_shift=float(diff[ix].mean()),uniform_margin_shift=float(diff.mean()),
            same_peak=sum(int(np.argmax(o['impact'][0])==np.argmax(o['impact'][1])) for o in data))
    out = Path('logs/chapter3_c_shared_region_occlusion_v1')
    out.mkdir(exist_ok=True)
    s.write(out/'observations.json',observations)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
