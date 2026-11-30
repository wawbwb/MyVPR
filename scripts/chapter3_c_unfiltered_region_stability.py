"""Prospective unfiltered place sample for cross-view region stability."""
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
    def read(feature):
        x = agg.proj_c(s.context.native_feature_layout(feature.contiguous()))
        x = agg.norm_input(x.flatten(2).transpose(1,2))
        x,a,_ = agg.boqs[0](x)
        _,b,_ = agg.boqs[1](x)
        desc = F.normalize(agg.fc(torch.cat((a,b),1).transpose(1,2)).flatten(1))
        return desc,F.normalize(a.flatten(1)),F.normalize(b.flatten(1))
    previous = s.read(Path('logs/chapter3_c_shared_region_occlusion_v1/observations.json'))
    banned = {obs['row']//4 for obs in previous}
    eligible = [p for p in test.tolist() if p not in banned]
    places = torch.tensor(np.random.default_rng(20261122).choice(eligible,640,replace=False))
    refs = bank['values'][refids].cuda()
    records = []
    loader = iter(d.loader(places,ds,labels))
    for pair in places.split(2):
        maps = []
        for place in pair.tolist():
            imgs,_,meta = next(loader)
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],rtol=0,atol=0)
            _,last = cap(imgs[0,:3].cuda())
            _,_,raw = model.neck((last,last,last))
            maps.append(last+s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0])))
        tokens = [F.normalize(x.flatten(2).transpose(1,2),dim=-1) for x in maps]
        for slot,place in enumerate(pair.tolist()):
            target = int(torch.searchsorted(gallery,place))
            for view in range(3):
                row = place*4+view
                f = maps[slot][view:view+1]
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
                candidates = (32*order.max(0).values+order.sum(0)).argsort(stable=True)[:4]
                scores = torch.cat((desc,masked)) @ refs.T
                ranks = 1+(scores>scores[:,target:target+1]).sum(1)
                obs = dict(row=row,base=int(ranks[0]))
                for name,i in [('same',slot),('wrong',1-slot)]:
                    other = tokens[i][[j for j in range(3) if j!=view]]
                    repeat = (tokens[slot][view] @ other.transpose(1,2)).amax(2).mean(0).reshape(h,w)
                    regional = F.avg_pool2d(repeat[None,None],(h//4,w//4)).flatten()[candidates]
                    for rule,idx in [('unstable',regional.argmin()),('stable',regional.argmax())]:
                        region = int(candidates[idx])
                        obs[name+'_'+rule] = int(ranks[1+region])
                records.append(obs)
        if len(records)%384==0:
            print('queries',len(records),flush=True)
    cap.close()
    ranks = {key:np.array([r[key] for r in records]) for key in records[0]}
    archived = np.load('logs/chapter3_c_radial_direction_v1/ranks.npz')
    ix = np.searchsorted(archived['query'],ranks['row'])
    np.testing.assert_array_equal(archived['query'][ix],ranks['row'])
    np.testing.assert_array_equal(archived['ab'][ix],ranks['base'])
    summary = dict(places=len(places),eligible=len(eligible),queries=len(records),gallery=len(gallery))
    for name,r in ranks.items():
        if name=='row':
            continue
        summary[name] = {str(k):dict(correct=int((r<=k).sum()),fixed=int(((r<=k)&(ranks['base']>k)).sum()),lost=int(((r>k)&(ranks['base']<=k)).sum())) for k in (1,10)}
    out = Path('logs/chapter3_c_unfiltered_region_stability_v1')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'ranks.npz',**ranks)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
