"""Remove the regional information predictable from the frozen global descriptor."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_post_b_readout_probe as probe
from scripts import chapter3_c_post_b_public_mean as public

m,s=probe.m,probe.s
OUT=Path('logs/chapter3_c_complement_prediction_v1')


class Predictor(nn.Module):
    def __init__(self, dimension, channels):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dimension,64),nn.GELU(),nn.Linear(64,channels))

    def forward(self, z):
        return self.net(z)


def fit(z,target,seed,paired):
    torch.manual_seed(seed)
    model=Predictor(z.shape[1],target.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rows=torch.arange(len(z),device=z.device)
    other=rows if paired else (rows+4*211)%len(rows)
    for _ in range(384):
        ids=torch.randint(len(z),(96,),device=z.device)
        loss=F.mse_loss(model(z[ids]),target[other[ids]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def search(base, q, g, truth, banks):
    db=torch.from_numpy(base[g]).cuda()
    result={}
    for name,aux in banks.items():
        gallery=None if aux is None else aux[g].contiguous()
        hits=[]
        for i in range(0,len(q),48):
            ids=q[i:i+48]
            score=torch.from_numpy(base[ids]).cuda()@db.T
            if gallery is not None:
                score=.95*score+.05*(aux[ids]@gallery.T)
            top=score.topk(10).indices.cpu().numpy()
            for row,gt in zip(top,truth[i:i+len(ids)]):
                hits.append([np.isin(row[:k],gt).any() for k in (1,10)])
        result[name]=np.asarray(hits)
    return result


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(m.OUT/'train.pt',weights_only=True)
    pooled=torch.load(probe.OUT/'post_b.pt',weights_only=True).cuda()
    z=data['target'].cuda()
    y=F.normalize(F.normalize(pooled,dim=1).mean((2,3)))
    order=np.random.default_rng(813).permutation(len(data['places']))
    train,held=[(p[:,None]*4+np.arange(4)).ravel() for p in (order[:470],order[470:])]
    heads={f'{arm}_{seed}':fit(z[train],y[train],seed,paired)
           for arm,paired in [('paired',True),('wrong',False)] for seed in m.SEEDS}
    mean=y[train].mean(0)
    with torch.inference_mode():
        reference=(y[held]-mean).square().mean().item()
        diag={k:1-(y[held]-h(z[held])).square().mean().item()/reference for k,h in heads.items()}
        global_mean=z[train].mean(0)
        train_z=z[train]-global_mean
        kernel=train_z@train_z.T
        identity=torch.eye(len(train),device='cuda')
        candidates={}
        for penalty in (.1,1.,10.):
            weight=train_z.T@torch.linalg.solve(kernel+penalty*identity,y[train]-mean)
            prediction=(z[held]-global_mean)@weight+mean
            diag[f'ridge_{penalty}']=1-(y[held]-prediction).square().mean().item()/reference
            candidates[penalty]=weight
        selected=max(candidates,key=lambda t:diag[f'ridge_{t}'])
        ridge=candidates[selected]
        del candidates,train_z,kernel,identity,weight
    s.readout.atomic_save(OUT/'weights.pt',dict(mean=mean.cpu(),heads={k:v.state_dict() for k,v in heads.items()},
        global_mean=global_mean.cpu(),ridge=ridge.cpu(),ridge_penalty=selected))
    del pooled,z,y
    torch.cuda.empty_cache()
    report={'held_r2':diag,'ridge_penalty':selected}
    with torch.inference_mode():
        for tag,uniform,q,g,truth,_,_ in m.graph.public_banks():
            base=np.empty_like(uniform)
            assert s.retrieval.load_shards(m.region.OUT/tag/'predicted',len(base),base)==len(base)
            pool=torch.load(public.OUT/f'{tag}_pool.pt',weights_only=True).cuda()
            y=F.normalize(pool.mean(2))
            del pool
            banks={'base':None,'raw':y,'centered':F.normalize(y-mean)}
            ridge_prediction=torch.cat([(torch.from_numpy(base[i:i+256]).cuda()-global_mean)@ridge+mean
                                         for i in range(0,len(base),256)])
            banks['ridge']=F.normalize(y-ridge_prediction)
            del ridge_prediction
            for name,model in heads.items():
                predict=torch.cat([model(torch.from_numpy(base[i:i+256]).cuda()) for i in range(0,len(base),256)])
                banks[name]=F.normalize(y-predict)
            hits=search(base,q,g,truth,banks)
            with np.load(public.OUT/f'{tag}_hits.npz') as old:
                np.testing.assert_array_equal(hits['base'],old['base'])
                np.testing.assert_array_equal(hits['raw'],old['mean'])
            b=hits['base']
            report[tag]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~b).sum(0).tolist(),
                                lost=(b&~v).sum(0).tolist()) for k,v in hits.items()}
            np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
            s.write(OUT/'summary.json',report)
            print(tag,diag,{k:v['correct'] for k,v in report[tag].items()},flush=True)
            del banks,y


if __name__=='__main__':
    main()
