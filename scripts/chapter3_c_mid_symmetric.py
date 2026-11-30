"""Apply the original mid-layer residual symmetrically; no graph or refitting."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_mid_layout as m
s,d,region=m.s,m.d,m.region
OUT=Path('logs/chapter3_c_mid_symmetric_v1')


@torch.inference_mode()
def evaluate(x,base,q,g,truth,heads):
    result={}
    for seed,h in heads.items():
        bank={}
        for name,ids in [('g',g),('q',q)]:
            rows=[]
            for block in np.array_split(ids,np.arange(48,len(ids),48)):
                t=x[block].cuda()
                delta=h(torch.cat((t,t),1))
                rows.append(F.normalize(torch.from_numpy(base[block]).cuda()+delta).cpu())
            bank[name]=torch.cat(rows)
        db=bank['g'].cuda()
        hits=[]
        for i,v in enumerate(bank['q'].split(48)):
            top=(v.cuda()@db.T).topk(10).indices.cpu().numpy()
            hits.extend([[np.isin(p[:k],gt).any() for k in (1,10)] for p,gt in zip(top,truth[48*i:48*i+len(v)])])
        result[seed]=np.array(hits)
        del db
    return result


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    heads=m.build_heads(12288)
    orig=Path('logs/chapter3_c_mid_regional_fit_v1')
    heads.load_state_dict(torch.load(orig/'heads.pt',weights_only=True))
    summary={}
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),m.graph.public_banks()):
        tag,uniform,q,g,truth,_,_=entry
        folder=region.OUT/tag
        v=np.empty_like(uniform)
        assert s.retrieval.load_shards(folder/'predicted',len(ds),v)==len(ds)
        cache=OUT/f'{tag}_gallery.pt'
        if not cache.exists():
            parts=[]
            for imgs,ids in DataLoader(Subset(ds,g.tolist()),batch_size=4,num_workers=4):
                maps,last=cap(imgs.cuda())
                z=F.layer_norm(maps[10].permute(0,2,3,1),(768,))@proj
                parts.append(F.adaptive_avg_pool2d(z.permute(0,3,1,2),(4,4)).cpu())
            s.readout.atomic_save(cache,torch.cat(parts))
        x=torch.cat((torch.load(cache,weights_only=True),torch.load(m.OUT/f'{tag}_inputs.pt',weights_only=True)))
        hits=evaluate(x,v,q,g,truth,heads)
        old=np.load(orig/f'{tag}_predicted.npz')
        hits['base']=old['base']
        summary[tag]={k:z.sum(0).tolist() for k,z in hits.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',summary)
        print(tag,summary[tag],flush=True)
    cap.close()

if __name__=='__main__':
    main()
