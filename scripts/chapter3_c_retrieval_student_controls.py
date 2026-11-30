"""Matched depth and initialization controls for the single-encoding retrieval student."""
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
s = graph.shared
OUT = Path('logs/chapter3_c_retrieval_student_controls_v1')
SEEDS = (42,43,44)
ARMS = tuple(f'{mode}_{seed}' for seed in SEEDS for mode in ('cross','early','mid'))


def head_input(x,name):
    mode = name.split('_')[0]
    if mode == 'cross':
        return x
    early,mid = x.chunk(2,dim=1)
    layer = early if mode=='early' else mid
    return torch.cat((layer,layer),dim=1)


@torch.no_grad()
def encode(images,cap,model,proj):
    last,b,z = d.features(images,cap,model,proj)
    base = model.readout((last+b).contiguous())
    return F.adaptive_avg_pool2d(z[:,96:],(4,4)),base


def train_heads(heads,x,base):
    rng = np.random.default_rng(42)
    opt = torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    labels = torch.arange(len(base),device='cuda')//4
    for step in range(256):
        places = rng.choice(len(base)//4,32,replace=False)
        ix = torch.as_tensor(4*places+rng.integers(4,size=len(places)),device='cuda')
        opt.zero_grad(set_to_none=True)
        for name,h in heads.items():
            desc = F.normalize(base[ix]+h(head_input(x[ix],name)),dim=1)
            scores = desc@base.T/.05
            scores = scores.scatter(1,ix[:,None],-torch.inf)
            positives = labels[ix,None]==labels[None,:]
            loss = (scores.logsumexp(1)-scores.masked_fill(~positives,-torch.inf).logsumexp(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
        opt.step()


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
    cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    gallery=bank['values'][train[:,None]*4+torch.arange(4)].flatten(0,1).cuda()
    heads=torch.nn.ModuleDict()
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=torch.nn.Sequential(torch.nn.Conv2d(192,32,1),torch.nn.GELU(),
            torch.nn.Conv2d(32,32,3,padding=1,groups=32),torch.nn.GELU(),
            torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(32,gallery.shape[1],bias=False)).cuda()
        torch.nn.init.zeros_(net[-1].weight)
        for mode in ('cross','early','mid'):
            heads[f'{mode}_{seed}']=copy.deepcopy(net)
    weights=OUT/'heads.pt'
    if not weights.exists():
        xs=[]
        with torch.no_grad():
            for i,(images,_,meta) in enumerate(d.loader(train,ds,labels)):
                place=int(train[i])
                torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],atol=0,rtol=0)
                images=images[0].cuda()
                x,base=encode(images,cap,model,proj)
                torch.testing.assert_close(base,gallery[i*4:i*4+4],rtol=.001,atol=.00003)
                xs.append(x.cpu())
        train_heads(heads,torch.cat(xs).cuda(),gallery)
        s.readout.atomic_save(weights,heads.state_dict())
        print('trained nine students',flush=True)
    heads.load_state_dict(torch.load(weights,weights_only=True))
    heads.eval().requires_grad_(False)
    del bank,gallery
    report=dict(train_places=len(train),params=sum(p.numel() for p in net.parameters()),datasets={})
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        tag,values,q,g,truth,archived,_=entry
        db=torch.from_numpy(values[g]).cuda()
        arms=('base',*ARMS)
        hits={k:[] for k in arms}
        offset=0
        for images,ids in DataLoader(Subset(ds,q),batch_size=4,num_workers=2):
            np.testing.assert_array_equal(ids.numpy(),q[offset:offset+len(ids)])
            x,base=encode(images.cuda(),cap,model,proj)
            torch.testing.assert_close(base.cpu(),torch.from_numpy(values[ids.numpy()]),rtol=.001,atol=3e-5)
            for name in arms:
                desc=base if name=='base' else F.normalize(base+heads[name](head_input(x,name)),dim=1)
                top=(desc@db.T).topk(10).indices.cpu().numpy()
                hits[name].extend([[np.isin(row[:k],gt).any() for k in (1,10)] for row,gt in zip(top,truth[offset:offset+len(ids)])])
            offset+=len(ids)
        del db
        hits={k:np.array(v) for k,v in hits.items()}
        base=hits['base']
        assert base[:,0].tolist()==archived
        with np.load(previous.OUT/f'{tag}_hits.npz') as old:
            np.testing.assert_array_equal(old['base'],base)
            np.testing.assert_array_equal(old['retrieval'],hits['cross_42'])
        rows={k:dict(correct=v.sum(0).tolist(),fixed=(v&~base).sum(0).tolist(),lost=(~v&base).sum(0).tolist()) for k,v in hits.items()}
        report['datasets'][tag]=rows
        np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
        print(tag,rows,flush=True)
    cap.close()
    s.write(OUT/'summary.json',report)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
