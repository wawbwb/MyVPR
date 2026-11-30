"""Query-only quadrant residual ablation and per-query matched global controls."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
s = graph.shared
OUT = Path('logs/chapter3_c_quadrant_residual_v1')
REGIONS = ('tl','tr','bl','br')


def descriptors(model,images):
    layers = s.selected_features(model,images)
    last = layers[-1]
    _,_,raw = model.neck(layers)
    b = s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
    yield 'full', model.readout((last+b).contiguous())
    lengths = b.norm(dim=1,keepdim=True)
    total = lengths.sum((2,3),keepdim=True)
    height,width = b.shape[-2:]
    for k,name in enumerate(REGIONS):
        row,col = divmod(k,2)
        mask = torch.ones_like(b[:,:1])
        mask[:,:,row*(height//2):height if row else height//2,
             col*(width//2):width if col else width//2] = 0
        retained = (lengths*mask).sum((2,3),keepdim=True)
        gain = retained / total.clamp_min(1e-12)
        yield name, model.readout((last+b*mask).contiguous())
        yield name+'_global', model.readout((last+gain*b).contiguous())


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),regions=list(REGIONS),
        matched='sum of patch residual norms',gallery='frozen A+B'),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    model = s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    report = {}
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        tag,values,q,g,truth,archived,_ = entry
        db = torch.from_numpy(values[g]).cuda()
        hits = {}
        offset = 0
        for images,ids in DataLoader(Subset(ds,q),batch_size=4,num_workers=2):
            np.testing.assert_array_equal(ids.numpy(),q[offset:offset+len(ids)])
            for name,desc in descriptors(model,images.cuda()):
                if name=='full':
                    torch.testing.assert_close(desc.cpu(),torch.from_numpy(values[ids.numpy()]),rtol=.001,atol=3e-5)
                top = (desc@db.T).topk(10).indices.cpu().numpy()
                hits.setdefault(name,[]).extend([[np.isin(pred[:k],gt).any() for k in (1,10)]
                    for pred,gt in zip(top,truth[offset:offset+len(ids)])])
            offset += len(ids)
        del db
        hits = {k:np.array(v) for k,v in hits.items()}
        base = hits['full']
        assert base[:,0].tolist()==archived
        rescued = np.stack([hits[k] & ~base for k in REGIONS])
        local = rescued.any(0)
        global_fix = np.stack([hits[k+'_global'] & ~base for k in REGIONS]).any(0)
        previous = Path('logs/chapter3_c_residual_strength_v1')/f'{tag}_hits.npz'
        with np.load(previous) as old:
            np.testing.assert_array_equal(old['full'],base)
            previous_fix = old['oracle'] & ~base
        rows = {k:dict(correct=v.sum(0).tolist(),fixed=(v&~base).sum(0).tolist(),
                       lost=(base&~v).sum(0).tolist()) for k,v in hits.items()}
        report[tag] = dict(queries=offset,hits=rows,local_union=local.sum(0).tolist(),
            matched_global_union=global_fix.sum(0).tolist(),
            local_only_vs_matched=(local&~global_fix).sum(0).tolist(),
            local_only_vs_all_global=(local&~(global_fix|previous_fix)).sum(0).tolist(),
            unique_to_one_region=(rescued.sum(0)==1).sum(0).tolist())
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,report[tag],flush=True)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
