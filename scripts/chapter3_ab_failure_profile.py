"""Measure where A+B loses the true reference and audit local cues by rank."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_readout_localization as trace

m,s,region=trace.m,trace.s,trace.region
OUT=Path('logs/chapter3_ab_failure_profile_v1')


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    report={}
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(region.OUT/tag/'predicted',len(base),base)==len(base)
        db=torch.from_numpy(base[g]).cuda()
        ranks=[]
        for offset in range(0,len(q),48):
            ids=q[offset:offset+48]
            scores=(torch.from_numpy(base[ids]).cuda()@db.T).cpu().numpy()
            for z,positive in zip(scores,truth[offset:offset+len(ids)]):
                ranks.append(1+int((z>z[positive].max()).sum()) if len(positive) else len(g)+1)
        ranks=np.asarray(ranks)
        with np.load(trace.OUT/f'{tag}.npz') as local:
            n=int(local['error_count'])
            qr=np.searchsorted(q,local['rows'][:,0])
            assert (ranks[qr[:n]]>1).all() and (ranks[qr[n:]]==1).all()
            local_support=(local['post_local']>0)&(local['post_aligned']>0)
            statistics={}
            for label,lo,hi in [('rank2',2,2),('rank3_5',3,5),('rank6_10',6,10),('rank_gt10',11,len(g)+1)]:
                mask=(ranks[qr[:n]]>=lo)&(ranks[qr[:n]]<=hi)
                statistics[label]={'count':int(mask.sum()),'local_agree':int((mask&local_support[:n]).sum()),
                                   'median_ab_gap':float(np.median(-local['post_global'][:n][mask])) if mask.any() else None}
            report[tag]=dict(queries=len(q),r1=int((ranks==1).sum()),r10=int((ranks<=10).sum()),
                bands=statistics,near_correct_count=n,near_correct_local_agree=int(local_support[n:].sum()))
            np.savez_compressed(OUT/f'{tag}.npz',query=q,rank=ranks)
        del db
    s.write(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
