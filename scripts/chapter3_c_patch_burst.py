"""Frozen BoQ discount for spatially nonlocal, repeated patch features."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_spatial_relation as anchor
from scripts import chapter3_c_database_graph as graph
s = anchor.shared
OUT = Path('logs/chapter3_c_patch_burst_v1')


def encode(agg,f,gen):
    z = agg.proj_c(s.context.native_feature_layout(f.contiguous()))
    h,w = z.shape[-2:]
    tokens = agg.norm_input(z.flatten(2).transpose(1,2))
    u = F.normalize(tokens,dim=-1)
    sim = u @ u.transpose(1,2)
    loc = torch.arange(h*w,device='cuda')
    near = ((loc[:,None]//w-loc//w).abs()<=2)&((loc[:,None]%w-loc%w).abs()<=2)
    density = sim.masked_fill(near,-torch.inf).topk(8).values.mean(-1)
    bias = -.25*((density-density.mean(1,keepdim=True))/density.std(1,keepdim=True).clamp_min(1e-8)).clamp(-3,3)
    perm = torch.rand(bias.shape,generator=gen,device='cuda').argsort(1)
    x,first,_ = agg.boqs[0](tokens)
    last = agg.boqs[1]
    x = last.encoder(x)
    q = last.queries.repeat(len(x),1,1)
    q = last.norm_q(q+last.self_attn(q,q,q)[0])
    outputs = {}
    for name,b in [('base',None),('discount',bias),('shuffled',bias.gather(1,perm)),('promote',-bias)]:
        mask = None if b is None else b[:,None,None].expand(-1,last.cross_attn.num_heads,q.shape[1],-1).reshape(-1,q.shape[1],h*w)
        out = last.cross_attn(q,x,x,attn_mask=mask,average_attn_weights=False)[0]
        joined = torch.cat((first,last.norm_out(out)),1)
        outputs[name] = F.normalize(agg.fc(joined.transpose(1,2)).flatten(1))
    return outputs


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    summary = {}
    model = s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    for ds,(tag,baseline,q,g,truth,archived,_) in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        gen = torch.Generator(device='cuda').manual_seed(42)
        banks = {k:np.empty_like(baseline) for k in ('discount','shuffled','promote')}
        for images,ids in DataLoader(ds,batch_size=4,num_workers=4):
            f = anchor.enhanced(model,images.cuda())
            values = encode(model.visual.aggregator,f,gen)
            torch.testing.assert_close(values.pop('base').cpu(),torch.from_numpy(baseline[ids.numpy()]),rtol=.001,atol=.00003)
            for name,x in values.items():
                banks[name][ids.numpy()] = x.cpu().numpy()
        hits = {}
        for k,values in [('base',baseline),*banks.items()]:
            refs = torch.from_numpy(values[g]).cuda()
            pred = np.concatenate([(torch.from_numpy(values[part]).cuda() @ refs.T).topk(10).indices.cpu().numpy() for part in np.array_split(q,np.arange(64,len(q),64))])
            hits[k] = np.array([[np.isin(p[:j],gt).any() for j in (1,10)] for p,gt in zip(pred,truth)])
            del refs
        assert hits['base'][:,0].tolist()==archived
        summary[tag] = {k:dict(correct=v.sum(0).tolist(),fixed=(v&~hits['base']).sum(0).tolist(),lost=(~v&hits['base']).sum(0).tolist()) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}.npz',**hits)
        s.write(OUT/'summary.json',summary)
        print(tag,summary[tag],flush=True)
        del banks,baseline,values

if __name__=='__main__':
    main()
