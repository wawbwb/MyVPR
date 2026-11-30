"""Can intermediate-layer patch matches distinguish a positive from the A+B impostor?"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_local_specificity as c

OUT = Path('logs/chapter3_c_local_rescue_probe_v1')


def probe(data, places):
    rows = (places[:, None]*4 + np.arange(4)).ravel()
    base = F.normalize(data['target'][rows].cuda())
    features = data['x'][rows].cuda().flatten(2)
    mean = F.normalize(features.mean(2))
    patches = F.normalize(features,dim=1).transpose(1,2)
    local = []
    for block in patches.split(8):
        scores = block[:, None] @ patches.transpose(1,2)[None]
        local.append((scores.amax(3).mean(2)+scores.amax(2).mean(2))*.5)
    local = torch.cat(local)
    ab = base @ base.T
    ids = torch.arange(len(base),device='cuda')
    same = ids[:,None]//4 == ids[None,:]//4
    pos = ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device='cuda'))%4
    impostor = ab.masked_fill(same,-torch.inf).argmax(1)
    def hits(score):
        return score.gather(1,pos)>score.masked_fill(same,-torch.inf).amax(1,keepdim=True)
    orig = hits(ab)
    summary = {'places':len(places),'trials':orig.numel(),'base_correct':int(orig.sum())}
    arrays = {'base':orig.cpu().numpy(),'places':data['places'][places].numpy()}
    for name, z in [('local',local),('mean',mean@mean.T)]:
        prefer = z.gather(1,pos)>z[ids,impostor,None]
        result = {'pair_wins_on_errors':int((prefer&~orig).sum()),'pair_losses_on_correct':int((~prefer&orig).sum())}
        for a in (0,.05,.15,.30,1.):
            hit = hits((1-a)*ab+a*z)
            fixed,lost = int((hit&~orig).sum()),int((orig&~hit).sum())
            key = str(a)
            result[key] = dict(fixed=fixed,lost=lost,net=fixed-lost)
            arrays[name+key] = hit.cpu().numpy()
        summary[name] = result
    return summary,arrays


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==c.s.budget.GPU and torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(c.m.OUT/'train.pt',weights_only=True)
    groups=np.random.default_rng(301).permutation(len(data['places']))
    dev,_=probe(data,groups[200:390])
    selected={name:max(('0','0.05','0.15','0.3','1.0'),key=lambda a:dev[name][a]['net']) for name in ('local','mean')}
    held,arrays=probe(data,groups[390:])
    np.savez_compressed(OUT/'held_hits.npz',**arrays)
    report=dict(dev=dev,selected=selected,held=held)
    c.s.write(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
