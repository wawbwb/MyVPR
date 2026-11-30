"""Paired training-only DropBlock retrieval branches on frozen A+B."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_spatial_relation as anchor
from scripts import chapter3_c_database_graph as graph

s = anchor.shared
OUT = Path('logs/chapter3_c_dropblock_branch_v1')
WEIGHT = .10
STEPS = 256


def train(heads):
    rng = np.random.default_rng(42)
    opt = torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    lossfn = s.VPRLossFunction()
    paths = [anchor.OUT/'training_cache'/f'{i:04d}.pt' for i in range(64)]
    for path in paths:
        assert s.sha(path)==s.read(path.with_suffix('.json'))['sha256']
    trace = []
    for step in range(STEPS):
        data = torch.load(paths[step%64],mmap=True,weights_only=True)
        x = data['features'].cuda()
        h,w = x.shape[-2:]
        y0,x0 = rng.integers(0,h-h//2+1),rng.integers(0,w-w//2+1)
        dropped = x.clone()
        dropped[:,:,y0:y0+h//2,x0:x0+w//2] = 0
        opt.zero_grad(set_to_none=True)
        row = {}
        for name,head in heads.items():
            v = F.normalize(head(dropped if name=='drop' else x))
            desc = torch.cat((data['base'].cuda()*(1-WEIGHT)**.5,v*WEIGHT**.5),dim=1)
            loss = s.gps_filtered_retrieval(lossfn,desc,data['labels'].cuda(),data['coords'].numpy())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            row[name] = float(loss.detach())
        opt.step()
        trace.append(row)
        if (step+1)%64==0:
            print('step',step+1,row,flush=True)
    s.readout.atomic_save(OUT/'heads.pt',heads.state_dict())
    s.write(OUT/'training.json',trace)


@torch.inference_mode()
def evaluate(heads):
    model = s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    summary = {}
    for ds,(tag,values,q,g,truth,archived,_) in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        vec = {name:torch.empty(len(ds),256,device='cuda') for name in heads}
        for images,rows in DataLoader(ds,batch_size=8,num_workers=4):
            for imgs,ids in zip(images.split(4),rows.split(4)):
                f = anchor.enhanced(model,imgs.cuda())
                if int(ids[0])%1024==0:
                    torch.testing.assert_close(model.readout(f).cpu(),torch.from_numpy(values[ids.numpy()]),rtol=.001,atol=.00003)
                for name,head in heads.items():
                    vec[name][ids.cuda()] = F.normalize(head(f))
        db = torch.from_numpy(values[g]).cuda()
        hits = {name:[] for name in ('base',*heads)}
        for i in range(0,len(q),32):
            idx = q[i:i+32]
            base = torch.from_numpy(values[idx]).cuda() @ db.T
            for name in hits:
                score = base if name=='base' else (1-WEIGHT)*base+WEIGHT*(vec[name][idx] @ vec[name][:len(g)].T)
                pred = score.topk(10).indices.cpu().numpy()
                hits[name].extend([[np.isin(p[:k],gt).any() for k in (1,10)] for p,gt in zip(pred,truth[i:i+len(idx)])])
        hits = {k:np.array(v) for k,v in hits.items()}
        assert hits['base'][:,0].tolist()==archived
        summary[tag] = {k:dict(correct=v.sum(0).tolist(),fixed=(v&~hits['base']).sum(0).tolist(),lost=(~v&hits['base']).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}.npz',**hits)
        s.write(OUT/'summary.json',summary)
        print(tag,summary[tag],flush=True)
        del db,vec


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    head = nn.Sequential(nn.Conv2d(768,64,1),nn.GELU(),nn.Conv2d(64,64,3,padding=1,groups=64),
                         nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,256))
    heads = nn.ModuleDict({name:copy.deepcopy(head) for name in ('plain','drop')}).cuda()
    if (OUT/'heads.pt').exists():
        heads.load_state_dict(torch.load(OUT/'heads.pt',weights_only=True))
    else:
        train(heads)
    evaluate(heads.eval())


if __name__=='__main__':
    main()
