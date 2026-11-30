"""Measure the effect of attenuating the frozen descriptor displacement."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_query_region_endpoints as endpoints


def blend(base, changed, amount):
    mixed = (1-amount)*base+amount*changed
    return mixed/np.linalg.norm(mixed,axis=1,keepdims=True)


@torch.inference_mode()
def main():
    m,s=endpoints.public.profile.m,endpoints.s
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.14)
    assert torch.cuda.mem_get_info()[0]>3600*1024**2
    out=endpoints.OUT
    with np.load(out/'hits.npz') as archived:
        orig=archived['base']
        focus=archived['focus']
        rank2=archived['baseline_rank2']
    for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
        if not tag.startswith('pitts30k-val'):
            continue
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
        result={}
        report={}
        for seed in endpoints.SEEDS:
            full=np.load(out/f'descriptors_{seed}.npy',mmap_mode='r')
            for amount in (.25,.5):
                small_q=blend(base[q],full[q],amount)
                small_g=blend(base[g],full[g],amount)
                for arm,bank in [('query',base[g]),('both',small_g)]:
                    name=f'{arm}_{amount}_{seed}'
                    _,hits=endpoints.evaluate(bank,small_q,truth)
                    result[name]=hits
                    report[name]=dict(correct=hits.sum(0).tolist(),fixed=(hits&~orig).sum(0).tolist(),
                                      lost=(~hits&orig).sum(0).tolist(),rank2_fixed=int((hits[:,0]&rank2).sum()),
                                      common_losses=int((~hits[focus,0]).sum()))
        np.savez_compressed(out/'attenuation_hits.npz',**result)
        s.write(out/'attenuation.json',report)
        print(report,flush=True)


if __name__=='__main__':
    main()
