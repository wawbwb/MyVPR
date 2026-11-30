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
from scripts import chapter3_c_depth_residual_factorial as d
s = anchor.shared
OUT = Path('logs/chapter3_c_place_frequency_burst_v1')


def fit(model):
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    args = s.rules.settings(True)
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    rng = np.random.default_rng(42)
    places = pool[rng.permutation(len(pool))[:256]]
    samples = []
    agg = model.visual.aggregator
    for p,(imgs,_,meta) in zip(places.tolist(),d.loader(places,ds,labels)):
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*p:4*p+4],rtol=0,atol=0)
        f = anchor.enhanced(model,imgs[0].cuda())
        z = agg.proj_c(s.context.native_feature_layout(f.contiguous()))
        u = F.normalize(agg.norm_input(z.flatten(2).transpose(1,2)),dim=-1)
        sel = np.stack([rng.choice(u.shape[1],32,replace=False) for _ in range(4)])
        samples.append(u[torch.arange(4)[:,None],sel].flatten(0,1))
    values = torch.stack(samples)
    train = values[:128].flatten(0,1)
    centers = train[rng.choice(len(train),128,replace=False)]
    for _ in range(12):
        ix = (train@centers.T).argmax(1)
        sums = torch.zeros_like(centers).index_add_(0,ix,train)
        centers = torch.where(sums.norm(dim=1,keepdim=True)>0,F.normalize(sums),centers)
    ix = (values[128:]@centers.T).argmax(2)
    present = torch.zeros((len(ix),len(centers)),device='cuda')
    present.scatter_(1,ix,1.)
    freq = present.sum(0)
    torch.save(dict(centers=centers.cpu(),frequency=freq.cpu(),places=places),OUT/'dictionary.pt')
    print('document frequency range',int(freq.min()),int(freq.max()),flush=True)
    return centers,freq,freq[rng.permutation(len(freq))]


def encode(agg,f,params):
    z = agg.proj_c(s.context.native_feature_layout(f.contiguous()))
    h,w = z.shape[-2:]
    tokens = agg.norm_input(z.flatten(2).transpose(1,2))
    u = F.normalize(tokens,dim=-1)
    sim = u @ u.transpose(1,2)
    loc = torch.arange(h*w,device='cuda')
    near = ((loc[:,None]//w-loc//w).abs()<=2)&((loc[:,None]%w-loc%w).abs()<=2)
    density = sim.masked_fill(near,-torch.inf).topk(8).values.mean(-1)
    bias = -.25*((density-density.mean(1,keepdim=True))/density.std(1,keepdim=True).clamp_min(1e-8)).clamp(-3,3)
    centers,freq,shuffled = params
    ids = (u@centers.T).argmax(2)
    local = (1+density.argsort(1).argsort(1)).float()/density.shape[1]
    biases = {'base':None,'discount':bias}
    for name,counts in [('frequency',freq),('shuffled',shuffled)]:
        priority = local*(.5+counts[ids]/128)
        idx = priority.argsort(dim=1,descending=True)
        biases[name] = torch.empty_like(bias).scatter_(1,idx,bias.sort(1).values)

    x,first,_ = agg.boqs[0](tokens)
    last = agg.boqs[1]
    x = last.encoder(x)
    q = last.queries.repeat(len(x),1,1)
    q = last.norm_q(q+last.self_attn(q,q,q)[0])
    outputs = {}
    for name,b in biases.items():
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
    params = fit(model)
    for ds,(tag,baseline,q,g,truth,archived,_) in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        gen = torch.Generator(device='cuda').manual_seed(42)
        banks = {k:np.empty_like(baseline) for k in ('discount','shuffled','frequency')}
        for images,ids in DataLoader(ds,batch_size=4,num_workers=4):
            f = anchor.enhanced(model,images.cuda())
            values = encode(model.visual.aggregator,f,params)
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
        old = np.load(Path('logs/chapter3_c_patch_burst_v1')/(tag+'.npz'))
        np.testing.assert_array_equal(old['discount'],hits['discount'])
        fixed = ~hits['base'][:,0]&hits['discount'][:,0]
        lost = hits['base'][:,0]&~hits['discount'][:,0]
        summary[tag]['prior_flips'] = {k:dict(retained=int(v[fixed,0].sum()),recovered=int(v[lost,0].sum())) for k,v in hits.items()}
        np.savez_compressed(OUT/f'{tag}.npz',**hits)
        s.write(OUT/'summary.json',summary)
        print(tag,summary[tag],flush=True)
        del banks,baseline,values

if __name__=='__main__':
    main()
