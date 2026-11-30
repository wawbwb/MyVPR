"""Matched-density regional intervention with disjoint support and retrieval images."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d

from scripts import chapter3_c_spatial_relation as anchor

@torch.inference_mode()
def main():
    os.chdir(ROOT)
    s = d.s
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path) == s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()

    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    train = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = torch.tensor(sorted(set(labels)-set(train.tolist())))
    rng = np.random.default_rng(20261123)
    queries = pool[rng.permutation(len(pool))[:512]]
    truth = torch.searchsorted(pool,queries).cuda()
    qvec = bank['values'][queries*4].cuda()
    refs = bank['values'][pool*4+3].cuda()
    hard = []
    for view in (1,3):
        scores = qvec @ bank['values'][pool*4+view].cuda().T
        scores.scatter_(1,truth[:,None],-torch.inf)
        hard.append(scores.argmax(1))
    supports = pool[hard[0].cpu()]
    groups = torch.unique(torch.cat((queries,supports)))
    qset,auxset = set(queries.tolist()),set(torch.cat((queries,supports)).tolist())
    agg = model.visual.aggregator
    aux,prepared = {},{}
    for place,(imgs,_,meta) in zip(groups.tolist(),d.loader(groups,ds,labels)):
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],rtol=0,atol=0)
        views = [0,1] if place in qset else [1]
        f = anchor.enhanced(model,imgs[0,views].cuda())
        z = agg.proj_c(s.context.native_feature_layout(f.contiguous()))
        h,w = z.shape[-2:]
        tokens = agg.norm_input(z.flatten(2).transpose(1,2))
        u = F.normalize(tokens,dim=-1)
        aux[place] = u[-1].cpu()
        if place not in qset:
            continue
        xq = u[0]
        loc = torch.arange(h*w,device='cuda')
        near = ((loc[:,None]//w-loc//w).abs()<=2)&((loc[:,None]%w-loc%w).abs()<=2)
        dens = (xq@xq.T).masked_fill(near,-torch.inf).topk(8).values.mean(1)
        tiles = (loc//w*4//h)*4+(loc%w*4//w)
        means = torch.stack([dens[tiles==j].mean() for j in range(16)])
        top = means.argsort(descending=True)[:4]
        j = (means[top[:-1]]-means[top[1:]]).argmin()
        chosen = top[j:j+2]
        x,first,_ = agg.boqs[0](tokens[:1])
        last = agg.boqs[1]
        x = last.encoder(x)
        q = last.queries.repeat(1,1,1)
        q = last.norm_q(q+last.self_attn(q,q,q)[0])
        desc = []
        for tile in [-1,*chosen.tolist()]:
            mask = None if tile==-1 else (-.5*(tiles==tile).float())[None].expand(q.shape[1],-1).contiguous()
            v = last.cross_attn(q,x,x,attn_mask=mask,average_attn_weights=False)[0]
            desc.append(F.normalize(agg.fc(torch.cat((first,last.norm_out(v)),1).transpose(1,2)).flatten(1)))
        desc = torch.cat(desc)
        torch.testing.assert_close(desc[0].cpu(),bank['values'][place*4],rtol=.001,atol=.00003)
        prepared[place]=(xq.cpu(),chosen.cpu(),means[chosen].cpu(),desc.cpu())
    inside = loc[(loc//w>0)&(loc//w<h-1)&(loc%w>0)&(loc%w<w-1)]
    def match(q,r):
        sim = q@r.T
        aligned = sum(sim[(inside+dy*w+dx)[:,None],(inside+dy*w+dx)[None,:]] for dy in (-1,0,1) for dx in (-1,0,1))/9
        return torch.stack((sim[inside[:,None],inside[None,:]].amax(1),aligned.amax(1)))
    rec = []
    for i,place in enumerate(queries.tolist()):
        query,chosen,means,desc = prepared[place]
        m = match(query.cuda(),aux[place].cuda())-match(query.cuda(),aux[int(supports[i])].cuda())
        pred = torch.stack([m[:,tiles[inside]==int(k)].mean(1) for k in chosen],1)
        score = desc.cuda()@refs.T
        gap = score[:,truth[i]]-score[:,hard[1][i]]
        delta = gap[1:]-gap[0]
        rec.append([*means.tolist(),*pred.flatten().tolist(),*delta.tolist(),*(score.argmax(1)==truth[i]).tolist(),*chosen.tolist()])
    a = np.asarray(rec)
    out = Path('logs/chapter3_c_repeat_neighborhood_pair_v1')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'cases.npz',places=queries.numpy(),support_negative=supports.numpy(),outcome_negative=pool[hard[1].cpu()].numpy(),observations=a)
    summary = dict(n=len(a),gallery=len(pool),median_density_difference=float(np.median(a[:,0]-a[:,1])),base_top1=int(a[:,8].sum()))
    effect = a[:,6:8]
    for name,cols in [('single',a[:,2:4]),('neighborhood',a[:,4:6])]:
        pick = cols.argmin(1)
        paired = effect[np.arange(len(a)),pick]-effect[np.arange(len(a)),1-pick]
        success = paired>0
        boot = rng.choice(success,(5000,len(a))).mean(1)
        summary[name] = dict(wins=int(success.sum()),ties=int((paired==0).sum()),halves=[int(x.sum()) for x in np.array_split(success,2)],interval=np.quantile(boot,[.025,.975]).tolist(),mean_margin_advantage=float(paired.mean()),top1_low=int(a[np.arange(len(a)),9+pick].sum()),top1_high=int(a[np.arange(len(a)),10-pick].sum()))
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
