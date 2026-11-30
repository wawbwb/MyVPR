"""Evaluate the frozen shared BoQ region router on the full Pitts validation gallery."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_query_region_ranking as c
from scripts import chapter3_c_bounded_metric as metric
from scripts import chapter3_ab_failure_profile as profile

s,region=c.s,c.region
OUT=Path('logs/chapter3_c_query_region_public_v1')


def read_many(agg,feat,heads):
    """Share frozen BoQ token and query encoders across the three models."""
    x=agg.norm_input(agg.proj_c(feat).flatten(2).transpose(1,2))
    regions={k:h.regions(feat) for k,h in heads.items()}
    output={k:[] for k in heads}
    for i,block in enumerate(agg.boqs):
        x=block.encoder(x)
        q=block.queries.repeat(len(x),1,1)
        q=block.norm_q(q+block.self_attn(q,q,q)[0])
        for name,h in heads.items():
            bias=h.bias(regions[name],q,i,feat.shape[-2:])
            mask=bias[:,None].expand(-1,block.cross_attn.num_heads,-1,-1).flatten(0,1)
            value=block.cross_attn(q,x,x,attn_mask=mask)[0]
            output[name].append(block.norm_out(value))
    return {k:F.normalize(agg.fc(torch.cat(v,1).transpose(1,2)).flatten(1)) for k,v in output.items()}


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3600*1024**2
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    predictor=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    state=torch.load(c.OUT/'weights.pt',weights_only=True,map_location='cpu')
    heads={}
    for seed in (42,43,44):
        key=f'shared_{seed}'
        heads[key]=c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
        heads[key].load_state_dict(state[key])
    datasets=s.retrieval.benchmark_datasets(322)
    for ds,entry in zip(datasets,profile.m.graph.public_banks()):
        tag,uniform,q,g,truth,_,_=entry
        if not tag.startswith('pitts30k-val'):
            continue
        base=np.empty_like(uniform)
        assert s.retrieval.load_shards(region.OUT/tag/'predicted',len(ds),base)==len(ds)
        baseline=metric.hits(base[g],base[q],truth,None)
        with np.load(metric.OUT/f'{tag}_hits.npz') as old:
            np.testing.assert_array_equal(baseline,old['base'])
        changed={k:np.empty_like(base) for k in heads}
        for step,(images,ids) in enumerate(DataLoader(ds,batch_size=4,num_workers=4)):
            feat=c.prior.extract(model,predictor,images,ids.tolist())
            values=read_many(agg,feat,heads)
            if step%500==0:
                np.testing.assert_allclose(model.readout(feat).cpu().numpy(),base[ids.numpy()],rtol=.001,atol=3e-5)
                if step==0:
                    for k,h in heads.items():
                        torch.testing.assert_close(values[k],c.read(agg,feat,h),rtol=.001,atol=3e-5)
                print(tag,'encoded',int(ids[-1])+1,'/',len(ds),flush=True)
            for k,v in values.items():
                changed[k][ids.numpy()]=v.cpu().numpy()
        result={'base':baseline}
        with np.load(profile.OUT/f'{tag}.npz') as ranks:
            np.testing.assert_array_equal(q,ranks['query'])
            rank2=ranks['rank']==2
        for key,descriptors in changed.items():
            result[key]=metric.hits(descriptors[g],descriptors[q],truth,None)
        report={k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                       lost=(~v&baseline).sum(0).tolist(),rank2_fixed=int((v[:,0]&rank2).sum()))
                for k,v in result.items()}
        np.savez_compressed(OUT/f'{tag}_hits.npz',**result,baseline_rank2=rank2)
        s.write(OUT/'summary.json',dict(rank2_count=int(rank2.sum()),models=report))
        print(tag,report,flush=True)


if __name__=='__main__':
    main()
