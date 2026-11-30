"""Factorial readout comparison for archived half-patch query flips."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_patch_phase_query as phase
s=phase.s
OUT=Path('logs/chapter3_c_phase_stage_pairs_v1')
NAMES=('last_mean','enh_mean','last_boq','enh_boq')


def stages(model,images):
    layers=s.selected_features(model,images)
    last=layers[-1]
    _,_,raw=model.neck(layers)
    enhanced=(last+s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))).contiguous()
    return [F.normalize(x.mean((2,3))) for x in (last,enhanced)]+[model.readout(x.contiguous()) for x in (last,enhanced)]


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    summary={}
    for ds,(tag,base,q,g,truth,archive,_) in zip(s.retrieval.benchmark_datasets(322),phase.graph.public_banks()):
        prev=np.load(phase.OUT/f'{tag}.npz')
        chosen=prev['queries']
        refs=torch.from_numpy(base[g]).cuda()
        records=[]
        for dx in (-7,7):
            h0,h1=prev['0'][:,0],prev[str(dx)][:,0]
            for i in np.flatnonzero(h0!=h1):
                j=int(chosen[i])
                img,_=ds[int(q[j])]
                x=img[None].cuda()
                pad=F.pad(x,(7,7,0,0),mode='reflect')
                shift=pad[:,:,:,7+dx:7+dx+x.shape[-1]].contiguous()
                orig,changed=stages(model,x),stages(model,shift)
                tops=[int((v[-1]@refs.T).argmax()) for v in (orig,changed)]
                assert (tops[0] in truth[j])==h0[i] and (tops[1] in truth[j])==h1[i]
                p,n=tops if h0[i] else tops[::-1]
                imgs=torch.stack([ds[int(g[k])][0] for k in (p,n)]).cuda()
                candidates=stages(model,imgs)
                margins=[[float((v*(pair[0]-pair[1])).sum()) for v,pair in zip(desc,candidates)] for desc in (orig,changed)]
                assert (margins[0][-1]>0)==h0[i] and (margins[1][-1]>0)==h1[i]
                records.append(dict(query=j,dx=dx,lost=bool(h0[i]),positive=p,negative=n,margins=margins))
        result={}
        for kind in ('lost','fixed'):
            rows=[r for r in records if r['lost']==(kind=='lost')]
            a=np.array([r['margins'] for r in rows])
            before,after=a[:,0]>0,a[:,1]>0
            flips=(before&~after) if kind=='lost' else (~before&after)
            result[kind]=dict(n=len(rows),unique_queries=len(set(r['query'] for r in rows)),
                same_flip=flips.sum(0).tolist(),baseline_pair_correct=before.sum(0).tolist(),
                shift_pair_correct=after.sum(0).tolist(),mean_delta=(a[:,1]-a[:,0]).mean(0).tolist(),
                mean_abs_delta=abs(a[:,1]-a[:,0]).mean(0).tolist())
        summary[tag]=result
        s.write(OUT/f'{tag}.json',records)
        print(tag,result,flush=True)
    s.write(OUT/'summary.json',dict(stages=NAMES,results=summary))

if __name__=='__main__':
    main()
