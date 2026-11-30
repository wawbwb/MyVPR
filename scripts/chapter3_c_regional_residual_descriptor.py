"""Single-stage regional pooling of frozen A+B residuals, with matched readouts."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
s = graph.shared
OUT = Path('logs/chapter3_c_regional_residual_descriptor_v2')
WEIGHT = .10


def regional(x,projection,grid):
    regions = F.adaptive_avg_pool2d(x,grid).flatten(2).transpose(1,2) @ projection
    return F.normalize(F.normalize(regions,dim=-1).flatten(1),dim=1)


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3300*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    projection=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(42))).Q.cuda()
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),alpha=WEIGHT,seed=42,primary='quadrants'),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    results={}
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        tag,values,q,g,truth,archived,_=entry
        folder=OUT/tag
        folder.mkdir(exist_ok=True)
        cache=[]
        for i,(images,ids) in enumerate(DataLoader(ds,batch_size=4,num_workers=2)):
            file=folder/f'batch_{i:05d}.pt'
            if file.exists():
                row=torch.load(file,weights_only=True)
                assert torch.equal(ids,row['ids'])
            else:
                layers=s.selected_features(model,images.cuda())
                last=layers[-1]
                _,_,raw=model.neck(layers)
                b=s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
                enhanced=(last+b).contiguous()
                if i%100==0:
                    torch.testing.assert_close(model.readout(enhanced).cpu(),torch.from_numpy(values[ids.numpy()]),rtol=.001,atol=3e-5)
                perm=torch.randperm(b.shape[2]*b.shape[3],generator=torch.Generator().manual_seed(43)).cuda()
                mixed=b.flatten(2).index_select(2,perm).reshape_as(b)
                regional_desc=dict(quadrants=regional(b,projection,(2,2)),
                                   stripes=regional(b,projection,(4,1)),shuffled=regional(mixed,projection,(2,2)),
                                   global_pool=regional(b,projection,(1,1)).repeat(1,4)*.5,
                                   enhanced=regional(enhanced,projection,(2,2)))
                row=dict(ids=ids.clone(),desc={k:v.cpu() for k,v in regional_desc.items()})
                s.readout.atomic_save(file,row)
            cache.append(row)
            if i%1000==0:
                print(tag,'encoded',4*i,len(ds),flush=True)
        assert torch.equal(torch.cat([p['ids'] for p in cache]),torch.arange(len(ds)))
        sides={k:torch.cat([p['desc'][k] for p in cache]).cuda() for k in cache[0]['desc']}
        db=torch.from_numpy(values[g]).cuda()
        refs={k:v[g] for k,v in sides.items()}
        hits={k:[] for k in ('base',*sides)}
        for j in range(0,len(q),32):
            ix=q[j:j+32]
            base=torch.from_numpy(values[ix]).cuda()@db.T
            for name in hits:
                scores=base if name=='base' else (1-WEIGHT)*base+WEIGHT*(sides[name][ix]@refs[name].T)
                top=scores.topk(10).indices.cpu().numpy()
                hits[name].extend([[np.isin(r[:k],gt).any() for k in (1,10)] for r,gt in zip(top,truth[j:j+len(ix)])])
        hits={k:np.array(v) for k,v in hits.items()}
        assert hits['base'][:,0].tolist()==archived
        results[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~hits['base']).sum(0).tolist(),lost=(~v&hits['base']).sum(0).tolist(),
                             quad_fixed=(hits['quadrants']&~v).sum(0).tolist(),quad_lost=(~hits['quadrants']&v).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        print(tag,results[tag],flush=True)
        s.write(OUT/'summary.json',results)
        del sides,refs,db,cache
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
