"""Fixed reciprocal graph transfer onto the archived predicted regional B."""
import math
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as g
s=g.shared
OUT=Path('logs/chapter3_c_predicted_b_graph_v1')

@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>4000*1024**2
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    g.OUT=OUT
    summary={}
    for ds in s.retrieval.benchmark_datasets(322):
        tag=ds.dataset_name+'_322'
        src=Path('logs/chapter3_region_predictor_cuda_v1')/tag
        assert s.read(src/'contract.json')['benchmark']==s.retrieval.metadata(ds)
        values=np.empty((len(ds),12288),np.float32)
        assert s.retrieval.load_shards(src/'predicted',len(ds),values)==len(ds)
        db=torch.from_numpy(values[:ds.num_references]).cuda()
        qs=torch.from_numpy(values[ds.num_references:]).cuda()
        folder=OUT/tag
        folder.mkdir(exist_ok=True)
        ids,scores=g.graph(db,folder)
        dirs,active,stats=g.directions(db,ids,scores)
        base=g.retrieve(qs,db,ds.ground_truth)
        assert base['outcomes']==s.read(src/'predicted.json')['outcomes']
        rows=dict(base=base)
        cos=1-.05**2/2
        for arm,direction in dirs.items():
            y=torch.empty_like(db)
            for start in range(0,len(db),128):
                sl=slice(start,start+128)
                v=db[sl]
                t=torch.from_numpy(direction[sl]).cuda()
                mask=torch.from_numpy(active[sl]).cuda()[:,None]
                y[sl]=torch.where(mask,F.normalize(cos*v+math.sqrt(1-cos*cos)*t),v)
            rows[arm]=g.retrieve(qs,y,ds.ground_truth)
            del y
        hits={k:np.asarray(v['outcomes'],bool) for k,v in rows.items()}
        np.savez_compressed(folder/'hits.npz',**hits)
        summary[tag]=dict(graph=stats,arms={k:dict(correct=int(v.sum()),fixed=int((v&~hits['base']).sum()),lost=int((~v&hits['base']).sum()),r10=rows[k]['recall'][2]) for k,v in hits.items()})
        s.write(OUT/'summary.json',summary)
        print(tag,summary[tag],flush=True)
        del db,qs,dirs,values

if __name__=='__main__':
    main()
