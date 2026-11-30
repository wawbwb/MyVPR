"""Five-seed mid-layer query head trained on the deployed regional B descriptors."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts import chapter3_c_depth_residual_factorial as d

from scripts import chapter3_c_patch_phase_student as previous
from scripts import chapter3_region_predictor_gpu as region
from scripts import chapter3_c_mid_view_balance as prior
s = graph.shared
OUT = Path('logs/chapter3_c_mid_layout_v1')
SEEDS = (42,43,44,45,46)
ARMS = tuple(f'plain_{seed}' for seed in SEEDS)


@torch.no_grad()
def encode(images,cap,model,proj):
    last,b,z = d.features(images,cap,model,proj)
    base = model.readout((last+b).contiguous())
    return F.adaptive_avg_pool2d(z[:,96:],(4,4)),base


def scramble(x,seed):
    rng=torch.Generator(device=x.device).manual_seed(seed)
    ix=torch.rand(len(x),16,device=x.device,generator=rng).argsort(1)
    return x.flatten(2).gather(2,ix[:,None].expand(-1,x.shape[1],-1)).reshape_as(x)


def build_heads(dim):
    heads=torch.nn.ModuleDict()
    for seed in SEEDS:
        torch.manual_seed(seed)
        h=torch.nn.Sequential(torch.nn.Conv2d(192,32,1),torch.nn.GELU(),
            torch.nn.Conv2d(32,32,3,padding=1,groups=32),torch.nn.GELU(),
            torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(32,dim,bias=False)).cuda()
        torch.nn.init.zeros_(h[-1].weight)
        heads[f'plain_{seed}']=h
    return heads


def evaluate(heads,x,base,q,g,truth):
    db=torch.from_numpy(base[g]).cuda()
    output={}
    for name,h in heads.items():
        hit=[]
        for i in range(0,len(q),48):
            block=x[i:i+48].cuda()
            v=F.normalize(torch.from_numpy(base[q[i:i+48]]).cuda()+h(torch.cat((block,block),1)))
            top=(v@db.T).topk(10).indices.cpu().numpy()
            hit.extend([[np.isin(row[:j],gt).any() for j in (1,10)] for row,gt in zip(top,truth[i:i+len(block)])])
        output[name]=np.array(hit)
    return output


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    path=d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(d.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(path),arms=list(ARMS),seed=42,steps=256,seeds=list(SEEDS),source=s.sha(previous.OUT/"completed.json")),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank=torch.load(path,mmap=True,weights_only=True)
    pool=torch.unique(torch.cat(bank['batches'][:64])//4)
    train=pool[np.random.default_rng(42).permutation(len(pool))[:int(.6*len(pool))]]
    args=d.s.rules.settings(True)
    model=d.s.intervention.build(args,torch.device('cuda')).eval().requires_grad_(False)
    fitted_b=region.predictor.load_head().cuda().eval()
    assert s.sha(region.SOURCE/'head.pt')==s.sha(region.OUT/'head.pt')
    cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    gallery=bank['values'][train[:,None]*4+torch.arange(4)].flatten(0,1).cuda()
    xs,regional=[],[]
    with torch.no_grad():
        for i,(images,_,meta) in enumerate(d.loader(train,ds,labels)):
            place=int(train[i])
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],atol=0,rtol=0)
            images=images[0].cuda()
            x,base=encode(images,cap,model,proj)
            torch.testing.assert_close(base,gallery[i*4:i*4+4],rtol=.001,atol=.00003)
            regional.append(torch.from_numpy(region.encode(model,fitted_b,images,list(range(4*place,4*place+4)))[1]))
            xs.append(x.chunk(2,dim=1)[1].cpu())
    x=torch.cat(xs)
    target=torch.cat(regional)
    s.readout.atomic_save(OUT/'train.pt',dict(x=x,target=target,places=train))
    heads=build_heads(target.shape[1])
    z=scramble(x.cuda(),1901)
    prior.train_heads(heads,torch.cat((z,z),1),target.cuda())
    heads.eval().requires_grad_(False)
    s.readout.atomic_save(OUT/'heads.pt',heads.state_dict())
    print('trained layout controls',flush=True)
    summary={}
    with torch.inference_mode():
        for ds,entry in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
            tag,uniform,q,g,truth,_,_=entry
            folder=region.OUT/tag
            predicted=np.empty_like(uniform)
            assert s.retrieval.load_shards(folder/'predicted',len(ds),predicted)==len(ds)
            blocks=[]
            for images,ids in DataLoader(Subset(ds,q.tolist()),batch_size=4,num_workers=4):
                x,base=encode(images.cuda(),cap,model,proj)
                torch.testing.assert_close(base.cpu(),torch.from_numpy(uniform[ids.numpy()]),rtol=.001,atol=.00003)
                blocks.append(x.chunk(2,dim=1)[1].cpu())
            x=torch.cat(blocks)
            s.readout.atomic_save(OUT/f'{tag}_inputs.pt',x)
            hits=evaluate(heads,scramble(x.cuda(),1902),predicted,q,g,truth)
            before=np.load(Path('logs/chapter3_c_mid_regional_fit_v1')/f'{tag}_predicted.npz')
            summary[tag]={k:[v.sum(0).tolist(),before[k].sum(0).tolist()] for k,v in hits.items()}
            np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
            s.write(OUT/'summary.json',summary)
            print(tag,summary[tag],flush=True)
    cap.close()
    s.seal(OUT)
    s.verify(OUT)

if __name__=='__main__':
    main()
