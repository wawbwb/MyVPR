"""Trace the correct and strongest incorrect candidate through B and BoQ."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_mid_layout as m

s,region=m.s,m.region
OUT=Path('logs/chapter3_readout_localization_v1')


def candidates(base,q,g,truth):
    db=torch.from_numpy(base[g]).cuda()
    found=[]
    for i in range(0,len(q),48):
        ids=q[i:i+48]
        scores=(torch.from_numpy(base[ids]).cuda()@db.T).cpu().numpy()
        for row,query,gt in zip(scores,ids,truth[i:i+len(ids)]):
            gt=np.asarray(gt,dtype=np.int64)
            if not len(gt):
                continue
            pos=gt[row[gt].argmax()]
            pos_score=float(row[pos])
            row[gt]=-np.inf
            neg=int(row.argmax())
            found.append((query,g[pos],g[neg],pos_score-float(row[neg])))
    wrong=[a for a in found if a[-1]<=0]
    correct=sorted((a for a in found if a[-1]>0),key=lambda a:a[-1])[:len(wrong)]
    return wrong+correct,len(wrong)


def extract(ds,rows,base,model,head):
    dataloader=DataLoader(Subset(ds,rows.tolist()),batch_size=4,num_workers=4)
    pre,post,full_pre=[],[],[]
    for images,ids in dataloader:
        layers=region.selected_features(model,images.cuda())
        last=layers[-1]
        _,_,raw=model.neck(layers)
        pred=head(region.predictor.regional_features(last)).squeeze(-1)
        gain=region.predictor.multipliers(last[:,:1],raw.norm(dim=1,keepdim=True).cpu(),
                                           pred.cpu(),ids.tolist())[1]
        after=(last+s.budget.allocate(last*(1-4e-6),raw,gain.cuda())).contiguous()
        np.testing.assert_allclose(model.readout(after).cpu().numpy(),base[ids.numpy()],
                                   rtol=.001,atol=3e-5)
        for feature,parts in [(last,pre),(after,post)]:
            patches=F.normalize(F.adaptive_avg_pool2d(feature,4),dim=1).flatten(2).transpose(1,2)
            parts.append(patches.cpu())
        full_pre.append(model.readout(last.contiguous()).cpu())
    return [torch.cat(a).cuda() for a in (pre,post,full_pre)]


def margins(pre,post,pre_global,base,idx):
    q,p,n=idx.T
    def cosine(z):
        return (z[q]*(z[p]-z[n])).sum(1)
    result={'pre_global':cosine(pre_global),'post_global':cosine(base)}
    for label,z in [('pre',pre),('post',post)]:
        def local(rows):
            sim=z[q]@z[rows].transpose(1,2)
            return .5*(sim.amax(1).mean(1)+sim.amax(2).mean(1))
        result[label+'_local']=local(p)-local(n)
        result[label+'_aligned']=cosine(F.normalize(z.flatten(1)))
    return {k:v.cpu().numpy() for k,v in result.items()}


def summarize(result,n):
    report={}
    for group,selection in [('error',slice(None,n)),('near_correct',slice(n,None))]:
        r={k:v[selection]>0 for k,v in result.items()}
        report[group]={'n':len(r['post_global']),'positive':{k:int(v.sum()) for k,v in r.items()}}
        for kind in ('local','aligned'):
            before,after=r['pre_'+kind],r['post_'+kind]
            report[group][kind]=dict(gained_after_b=int((~before&after).sum()),
                lost_after_b=int((before&~after).sum()),
                positive_after_b_but_wrong_global=int((after&~r['post_global']).sum()),
                gains_from_b_but_wrong_global=int((~before&after&~r['post_global']).sum()))
    return report


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    head=region.predictor.load_head().cuda().eval()
    report={}
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),m.graph.public_banks()):
        tag,uniform,q,g,truth,_,_=entry
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(region.OUT/tag/'predicted',len(ds),base)==len(ds)
        pairs,n=candidates(base,q,g,truth)
        indices=np.asarray([a[:3] for a in pairs],dtype=np.int64)
        rows=np.unique(indices)
        print(tag,'encoding',len(rows),'images for',n,'errors',flush=True)
        pre,post,pre_global=extract(ds,rows,base,model,head)
        idx=torch.from_numpy(np.searchsorted(rows,indices)).cuda()
        result=margins(pre,post,pre_global,torch.from_numpy(base[rows]).cuda(),idx)
        expected=np.asarray([a[-1] for a in pairs])
        np.testing.assert_allclose(result['post_global'],expected,atol=4e-5)
        np.testing.assert_array_equal(result['post_global']>0,expected>0)
        report[tag]=summarize(result,n)
        np.savez_compressed(OUT/f'{tag}.npz',rows=indices,error_count=n,**result)
        s.write(OUT/'summary.json',report)
        print(tag,report[tag],flush=True)


if __name__=='__main__':
    main()
