"""Replicate normalized regional mean and equal pooling on public validation sets."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_mid_layout as m

s, region = m.s, m.region
OUT = Path('logs/chapter3_c_post_b_public_mean_v1')


def evaluate(base, x, q, g, truth):
    db = torch.from_numpy(base[g]).cuda()
    banks = {'mean':F.normalize(x.mean(2)), 'equal':F.normalize(x.flatten(1))}
    hits = {k:[] for k in ('base','mean','equal')}
    for start in range(0,len(q),48):
        ids = q[start:start+48]
        score = torch.from_numpy(base[ids]).cuda() @ db.T
        scores = {'base':score}
        scores.update({k:.95*score+.05*(v[ids] @ v[g].T) for k,v in banks.items()})
        for name,z in scores.items():
            top = z.topk(10).indices.cpu().numpy()
            for row,gt in zip(top,truth[start:start+len(ids)]):
                hits[name].append([np.isin(row[:k],gt).any() for k in (1,10)])
    result = {k:np.array(v) for k,v in hits.items()}
    baseline = result['base']
    return result, {k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                           lost=(baseline&~v).sum(0).tolist()) for k,v in result.items()}


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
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
        del uniform
        cache=OUT/f'{tag}_pool.pt'
        if not cache.exists():
            parts=[]
            for i,(images,ids) in enumerate(DataLoader(ds,batch_size=4,num_workers=4)):
                layers=region.selected_features(model,images.cuda())
                last=layers[-1]
                _,_,raw=model.neck(layers)
                pred=head(region.predictor.regional_features(last)).squeeze(-1)
                w=region.predictor.multipliers(last[:,:1],raw.norm(dim=1,keepdim=True).cpu(),
                                               pred.cpu(),ids.tolist())[1]
                feat=(last+s.budget.allocate(last*(1-4e-6),raw,w.cuda())).contiguous()
                if i%500==0:
                    np.testing.assert_allclose(model.readout(feat).cpu().numpy(),base[ids.numpy()],
                                               rtol=.001,atol=3e-5)
                    print(tag,'encoded',int(ids[-1])+1,'/',len(ds),flush=True)
                parts.append(F.normalize(F.adaptive_avg_pool2d(feat,2),dim=1).flatten(2).cpu())
            s.readout.atomic_save(cache,torch.cat(parts))
        x=torch.load(cache,weights_only=True).cuda()
        hits,report[tag]=evaluate(base,x,q,g,truth)
        del x
        reference=np.load(Path('logs/chapter3_c_mid_regional_fit_v1')/f'{tag}_predicted.npz')
        np.testing.assert_array_equal(hits['base'],reference['base'])
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,len(q),report[tag],flush=True)


if __name__=='__main__':
    main()
