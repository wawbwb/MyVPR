"""Test a 12,288-D descriptor blend against the two-score C deployment."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_parallel_score_guard as guard

public,s=guard.public,guard.s
OUT=Path('logs/chapter3_c_single_vector_blend_v1')


def blend(base,changed):
    vector=.75*base+.25*changed
    return vector/np.linalg.norm(vector,axis=1,keepdims=True)


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3600*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    report={}
    for suffix,test,msls in [('msls',False,True),('public',False,False),('test',True,False)]:
        source=Path(f'logs/chapter3_c_online_rank_protection_{suffix}_v1')
        score_dir=guard.OUT.with_name(guard.OUT.name.replace('_v1','_test_v1')) if test else guard.OUT
        for _,tag,base,q,g,truth,archived,_,_,_ in public.benchmark(test,msls):
            with np.load(score_dir/f'{tag}.npz') as old:
                np.testing.assert_array_equal(archived,old['base'])
                result={'base':old['base']}
                rank2=old['rank2']
                for seed in (42,43,44):
                    name=f'online_{seed}'
                    changed=np.load(source/f'{name}.npy',mmap_mode='r')
                    result[f'pure_{seed}']=old[name]
                    result[f'score_{seed}']=old[f'{name}_0.25']
                    _,result[f'vector_{seed}']=public.endpoints.evaluate(
                        blend(base[g],changed[g]),blend(base[q],changed[q]),truth)
            b=result['base']
            report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                                lost=(b&~v).sum(0).tolist(),rank2_fixed=int((v[:,0]&rank2).sum()))
                         for k,v in result.items()}
            np.savez_compressed(OUT/f'{tag}.npz',**result,rank2=rank2)
            s.write(OUT/'summary.json',report)
            print(tag,{k:v['correct'] for k,v in report[tag].items()},flush=True)


if __name__=='__main__':
    main()
