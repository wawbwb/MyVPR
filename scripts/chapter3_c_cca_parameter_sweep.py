"""Exploratory validation sweep with frozen regional CCA projections."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_regional_projection_controls as controls

s,m = controls.s,controls.m
OUT = Path('logs/chapter3_c_cca_parameter_sweep_v1')
DIMS = (32,64,128)
WEIGHTS = (.01,.025,.05,.075,.10)


def evaluate(base,regional,q,g,truth,models):
    names = [(seed,dim,w) for seed in m.SEEDS for dim in DIMS for w in WEIGHTS]
    bank = {}
    for seed,dim,_ in names:
        key = (seed,dim)
        if key not in bank:
            mean,projection = models[f'cca_{seed}']
            bank[key] = F.normalize((regional-mean.cuda())@projection[:,:dim].cuda())
    db = torch.from_numpy(base[g]).cuda()
    result = {f'{seed}_{dim}_{w}':[] for seed,dim,w in names}
    result['base'] = []
    # Padded ground truth lets all recall checks stay on the GPU.
    labels = np.full((len(q),max(map(len,truth))),-1,dtype=np.int64)
    for i,row in enumerate(truth):
        labels[i,:len(row)] = row
    labels = torch.from_numpy(labels).cuda()
    galleries = {key:v[g].contiguous() for key,v in bank.items()}
    for i in range(0,len(q),48):
        ids = q[i:i+48]
        sim = torch.from_numpy(base[ids]).cuda()@db.T
        gt = labels[i:i+len(ids)]
        def observe(z):
            top = z.topk(10).indices
            hit = (top[:,:,None]==gt[:,None,:]).any(2)
            return torch.stack((hit[:,0],hit.any(1)),dim=1)
        result['base'].append(observe(sim))
        for (seed,dim),v in bank.items():
            auxiliary = v[ids]@galleries[(seed,dim)].T
            for w in WEIGHTS:
                result[f'{seed}_{dim}_{w}'].append(observe((1-w)*sim+w*auxiliary))
    return {k:torch.cat(v).cpu().numpy() for k,v in result.items()}


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    models=torch.load(controls.OUT/'weights.pt',weights_only=True,map_location='cpu')
    report={}
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
        pool=torch.load(controls.prior.public.OUT/f'{tag}_pool.pt',weights_only=True).cuda()
        regional=F.normalize(pool.mean(2))
        del pool
        hits=evaluate(base,regional,q,g,truth,models)
        b=hits['base']
        with np.load(controls.OUT/f'{tag}_hits.npz') as old:
            np.testing.assert_array_equal(b,old['base'])
            for seed in m.SEEDS:
                np.testing.assert_array_equal(hits[f'{seed}_128_0.05'],old[f'cca_{seed}'])
        report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                            lost=(b&~v).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,{f'{d}_{w}':[int(hits[f'{seed}_{d}_{w}'][:,0].sum()-b[:,0].sum())
                                for seed in m.SEEDS] for d in DIMS for w in WEIGHTS},flush=True)


if __name__=='__main__':
    main()
