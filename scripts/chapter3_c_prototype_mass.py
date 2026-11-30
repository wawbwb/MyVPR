"""Audit whether assignment mass improves the frozen local-prototype readout."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_local_prototypes as prior

m,s=prior.m,prior.s
OUT=Path('logs/chapter3_c_prototype_mass_v1')


class MassReadout(prior.LocalPrototypes):
    def __init__(self,arm):
        super().__init__(True)
        self.arm=arm

    def forward(self,x):
        tokens=F.normalize(self.project(x).flatten(2).transpose(1,2),dim=-1)
        centers=F.normalize(self.centers)
        assignment=(8*(tokens@centers.T)).softmax(2)
        mass=assignment.sum(1)
        residual=assignment.transpose(1,2)@tokens-mass[:,:,None]*centers[None]
        if self.arm=='permuted':
            mass=mass.roll(3,dims=1)
        z=F.normalize(residual,dim=-1)*mass.sqrt()[:,:,None]
        return z.flatten(1)


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    state=torch.load(prior.OUT/'weights.pt',weights_only=True,map_location='cpu')
    heads={}
    for seed in m.SEEDS:
        for arm in ('equal','mass','permuted'):
            h=(prior.LocalPrototypes(True) if arm=='equal' else MassReadout(arm)).cuda().eval()
            h.load_state_dict(state[f'aligned_{seed}'])
            heads[f'{arm}_{seed}']=h
    report={}
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        x=torch.cat([torch.load(prior.shared.symmetric.OUT/f'{tag}_gallery.pt',weights_only=True),
                     torch.load(m.OUT/f'{tag}_inputs.pt',weights_only=True)])
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(x),base)==len(x)
        hits=prior.shared.evaluate(heads,x,base,q,g,truth)
        with np.load(prior.OUT/f'{tag}_hits.npz') as old:
            hits['base']=old['base']
            for seed in m.SEEDS:
                np.testing.assert_array_equal(hits[f'equal_{seed}'],old[f'aligned_{seed}'])
        b=hits['base']
        report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                            lost=(b&~v).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        s.write(OUT/'summary.json',report)
        print(tag,{k:v['correct'] for k,v in report[tag].items()},flush=True)


if __name__=='__main__':
    main()
