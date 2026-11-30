"""Single-query horizontal patch-phase diagnostic with a whole-patch control."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts.chapter3_c_spatial_relation import enhanced
s = graph.shared
OUT = Path('logs/chapter3_c_patch_phase_v1')


def encode(model,images):
    return model.readout(enhanced(model,images))


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),pixel_offsets=[7,14],
        fusion='equal normalized sum of original, negative, positive',gallery='frozen A+B'),True)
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
            images = images.cuda()
            base = encode(model,images)
            torch.testing.assert_close(base.cpu(),torch.from_numpy(values[ids.numpy()]),rtol=.001,atol=3e-5)
            outputs = {'base':base}
            for delta in (7,14):
                pad = F.pad(images,(delta,delta,0,0),mode='reflect')
                width = images.shape[-1]
                left = encode(model,pad[:,:,:,2*delta:].contiguous())
                right = encode(model,pad[:,:,:,:width].contiguous())
                outputs[f'left{delta}'] = left
                outputs[f'right{delta}'] = right
                outputs[f'fused{delta}'] = F.normalize(base+left+right,dim=1)
            for name,desc in outputs.items():
                pred = (desc @ db.T).topk(10).indices.cpu().numpy()
                hits.setdefault(name,[]).extend([[np.isin(row[:k],gt).any() for k in (1,10)]
                    for row,gt in zip(pred,truth[offset:offset+len(ids)])])
            offset += len(ids)
        del db
        hits = {k:np.asarray(v) for k,v in hits.items()}
        assert hits['base'][:,0].tolist()==archived
        rows = {}
        for name,h in hits.items():
            rows[name] = dict(correct=h.sum(0).tolist())
            for ref in ('base','fused14'):
                rows[name][ref] = dict(fixed=(h&~hits[ref]).sum(0).tolist(),lost=(~h&hits[ref]).sum(0).tolist())
        report[tag] = dict(queries=offset,arms=rows)
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,rows['fused7'],rows['fused14'],flush=True)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
