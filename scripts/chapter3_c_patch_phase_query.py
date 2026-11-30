"""Probe query sensitivity to subpatch and whole-patch horizontal translations."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_spatial_relation as anchor
from scripts import chapter3_c_database_graph as graph
s = anchor.shared
OUT = Path('logs/chapter3_c_patch_phase_query_v1')


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    summary={}
    for ds,(tag,base,q,g,truth,archive,_) in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        chosen=np.arange(len(q))
        if len(q)>1500:
            chosen=np.sort(np.random.default_rng(20261122).choice(chosen,1500,replace=False))
        refs=torch.from_numpy(base[g]).cuda()
        results={}
        drift={}
        offset=0
        for imgs,rows in DataLoader(Subset(ds,q[chosen].tolist()),batch_size=4,num_workers=4):
            imgs=imgs.cuda()
            pad=F.pad(imgs,(14,14,0,0),mode='reflect')
            desc={}
            for dx in (0,-7,7,-14,14):
                crop=pad[:,:,:,14+dx:14+dx+imgs.shape[-1]].contiguous()
                desc[str(dx)]=model.readout(anchor.enhanced(model,crop))
            torch.testing.assert_close(desc['0'].cpu(),torch.from_numpy(base[rows.numpy()]),rtol=.001,atol=.00003)
            for dx in (7,14):
                desc['avg'+str(dx)]=F.normalize(desc['0']+desc[str(dx)]+desc[str(-dx)])
            for name,v in desc.items():
                pred=(v@refs.T).topk(10).indices.cpu().numpy()
                results.setdefault(name,[]).extend([[np.isin(row[:k],truth[i]).any() for k in (1,10)] for row,i in zip(pred,chosen[offset:offset+len(imgs)])])
                drift.setdefault(name,[]).extend((v-desc['0']).norm(dim=1).tolist())
            offset+=len(imgs)
        hits={k:np.array(v) for k,v in results.items()}
        np.testing.assert_array_equal(hits['0'][:,0],np.asarray(archive)[chosen])
        summary[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~hits['0']).sum(0).tolist(),lost=(~v&hits['0']).sum(0).tolist(),mean_l2=float(np.mean(drift[k]))) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}.npz',queries=chosen,**hits)
        s.write(OUT/'summary.json',summary)
        print(tag,summary[tag],flush=True)
        del refs

if __name__=='__main__':
    main()
