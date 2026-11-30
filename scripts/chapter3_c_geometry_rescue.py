"""Factorial GPU diagnostic of unique assignments and displacement agreement."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_local_rescue_probe as prior

OUT = Path('logs/chapter3_c_geometry_rescue_v1')
WEIGHTS = (0., .05, .15, .30, 1.)


def greedy(scores):
    # Allocate each patch at most once on each side.
    work = scores.clone()
    ids = torch.arange(len(work), device=work.device)
    total = torch.zeros_like(work[:,0,0])
    for _ in range(work.shape[1]):
        value, index = work.flatten(1).max(1)
        total += value
        work[ids,index//16,:] = -torch.inf
        work[ids,:,index%16] = -torch.inf
    return total/16


def chamfer(scores):
    return .5*(scores.amax(1).mean(1)+scores.amax(2).mean(1))


def probe(data, places):
    rows = (places[:,None]*4+np.arange(4)).ravel()
    base = F.normalize(data['target'][rows].cuda())
    patches = F.normalize(data['x'][rows].cuda().flatten(2),dim=1).transpose(1,2)
    ab = base @ base.T
    ids = torch.arange(len(base),device='cuda')
    cells = torch.arange(16,device='cuda')
    xy = torch.stack((cells//4,cells%4),dim=1)
    offsets = xy[None,:,:]-xy[:,None,:]
    banks = {k:[] for k in ('local','unique','translation','both')}
    for block in patches.split(4):
        scores = (block[:,None] @ patches.transpose(1,2)[None]).reshape(-1,16,16)
        forward = xy[scores.argmax(2)] - xy
        reverse = xy - xy[scores.argmax(1)]
        # One translation per pair, robust to outlier matches in either direction.
        votes = torch.cat((forward,reverse),dim=1).sort(dim=1).values
        center = (votes[:,15]+votes[:,16])*.5
        cost = (offsets[None]-center[:,None,None]).abs().sum(-1)
        corrected = scores-.10*cost
        for name,z in [('local',chamfer(scores)),('unique',greedy(scores)),
                       ('translation',chamfer(corrected)),('both',greedy(corrected))]:
            banks[name].append(z.reshape(len(block),-1))
    same = ids[:,None]//4==ids[None,:]//4
    pos = ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device='cuda'))%4
    def hits(z):
        return z.gather(1,pos)>z.masked_fill(same,-torch.inf).amax(1,keepdim=True)
    base_hits = hits(ab)
    imp = ab.masked_fill(same,-torch.inf).argmax(1)
    report,arrays = {},{'base':base_hits.cpu().numpy(),'places':data['places'][places].numpy()}
    for name,parts in banks.items():
        z = torch.cat(parts)
        pref = z.gather(1,pos)>z[ids,imp,None]
        if name=='local':
            old = pref
        good = pref & ~base_hits
        bad = ~pref & base_hits
        r = dict(good=int(good.sum()),bad=int(bad.sum()),retained=int((good&old).sum()),
                 old_bad_repaired=int((~old&base_hits&pref).sum()),new_bad=int((old&bad).sum()))
        arrays[name+'_pref'] = pref.cpu().numpy()
        for w in WEIGHTS:
            h = hits((1-w)*ab+w*z)
            fixed,lost = int((h&~base_hits).sum()),int((~h&base_hits).sum())
            r[str(w)] = [fixed,lost,fixed-lost]
            arrays[name+str(w)] = h.cpu().numpy()
        report[name] = r
    return report,arrays


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==prior.c.s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data = torch.load(prior.c.m.OUT/'train.pt',weights_only=True)
    groups = np.random.default_rng(301).permutation(len(data['places']))
    dev,_ = probe(data,groups[200:390])
    selected = {k:max(WEIGHTS,key=lambda w:v[str(w)][2]) for k,v in dev.items()}
    held,arr = probe(data,groups[390:])
    with np.load(prior.OUT/'held_hits.npz') as last:
        for w in WEIGHTS:
            np.testing.assert_array_equal(arr['local'+str(w)],last['local'+('0' if w==0 else str(w))])
    np.savez_compressed(OUT/'held.npz',**arr)
    report = dict(dev=dev,selected=selected,held=held)
    prior.c.s.write(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
