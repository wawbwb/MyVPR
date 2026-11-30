"""Frozen stage readout probes, standalone and fused retrieval on identical queries."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts import chapter3_c_spatial_relation as spatial
from scripts.train_hcen_vpr import tensor_hash

s = graph.shared
OUT = Path('logs/chapter3_c_stage_probes_v1')
ARMS = ('h1','h2','final')
SEED, BATCHES, STEPS = 42, 32, 128
WEIGHTS = (0., .01, .05, .1)


class Probe(nn.Sequential):
    def __init__(self, channels):
        super().__init__(nn.Conv2d(channels,32,1), nn.GELU(), nn.AdaptiveAvgPool2d(2),
                         nn.Flatten(), nn.Linear(128,128))

    def forward(self,x):
        return F.normalize(super().forward(x),dim=1)


class Stages:
    def __init__(self, model):
        self.model = model
        self.saved = {}
        for i, name in enumerate(ARMS[:2]):
            model.neck.stages[i].register_forward_hook(
                lambda m, args, out, key=name: self.saved.__setitem__(key,out))

    @torch.no_grad()
    def __call__(self,images):
        self.saved.clear()
        self.saved['final'] = spatial.enhanced(self.model,images)
        return self.saved


def fit(stages, batcher):
    paths=[]
    folder=OUT/'train'
    folder.mkdir(exist_ok=True)
    for i,(images,labels,coords) in enumerate(DataLoader(batcher,batch_size=None,num_workers=2)):
        path=folder/f'{i:03}.pt'
        paths.append(path)
        if path.exists():
            continue
        parts={k:[] for k in ARMS}
        for chunk in images.split(4):
            maps=stages(chunk.cuda())
            for k in ARMS:
                parts[k].append(maps[k].cpu().half())
        s.readout.atomic_save(path,dict(maps={k:torch.cat(v) for k,v in parts.items()},
                                        coords=coords,labels=labels))
    first=torch.load(paths[0],weights_only=True)
    heads=nn.ModuleDict()
    for k in ARMS:
        torch.manual_seed(SEED)
        heads[k]=Probe(first['maps'][k].shape[1]).cuda()
    path=OUT/'heads.pt'
    if path.exists():
        heads.load_state_dict(torch.load(path,weights_only=True))
        return heads.eval()
    opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    lossfn=s.VPRLossFunction()
    for step in range(STEPS):
        row=torch.load(paths[step%BATCHES],weights_only=True)
        opt.zero_grad(set_to_none=True)
        for k in ARMS:
            x=row['maps'][k].cuda().float()
            pred=torch.cat([heads[k](v) for v in x.split(8)])
            loss=s.gps_filtered_retrieval(lossfn,pred,row['labels'].cuda(),row['coords'].numpy())
            if not loss.isfinite():
                raise ValueError('Nonfinite probe loss')
            loss.backward()
        opt.step()
    s.readout.atomic_save(path,heads.state_dict())
    print('TRAINED', {k:sum(p.numel() for p in h.parameters()) for k,h in heads.items()},flush=True)
    return heads.eval()


@torch.inference_mode()
def encode(stages,heads,images):
    buf={k:[] for k in ('base',*ARMS)}
    for chunk in images.split(4):
        maps=stages(chunk.cuda())
        buf['base'].append(stages.model.readout(maps['final']).cpu())
        for k in ARMS:
            buf[k].append(heads[k](maps[k].half().float()).cpu())
    return {k:torch.cat(v) for k,v in buf.items()}


def hits(scores,truth):
    idx=scores.argmax(1).cpu().tolist()
    return [j in t for j,t in zip(idx,truth)]


def calibrate(stages,heads,batcher):
    banks=[]
    coords=[]
    for images,_,c in DataLoader(batcher,batch_size=None,num_workers=2):
        banks.append(encode(stages,heads,images))
        coords.append(c)
    coords=torch.cat(coords).numpy()
    refs=np.arange(3,len(coords),4)
    q=np.flatnonzero(np.arange(len(coords))%4!=3)
    truth=[[int(i//4)] for i in q]
    safe=graph.distance_metres(coords[q],coords[refs])>=25
    safe[np.arange(len(q)),q//4]=True
    mask=torch.from_numpy(~safe).cuda()
    sims={}
    for k in banks[0]:
        v=torch.cat([b[k] for b in banks]).cuda()
        sims[k]=v[q]@v[refs].T
    counts={k:[sum(hits(((1-w)*sims['base']+w*sims[k]).masked_fill(mask,-torch.inf),truth))
               for w in WEIGHTS] for k in ARMS}
    # One common weight, maximize total correct over arms. Prefer smaller weights on ties.
    chosen=WEIGHTS[int(np.argmax(np.sum(list(counts.values()),axis=0)))]
    s.write(OUT/'calibration.json',dict(queries=len(q),counts=counts,weight=chosen))
    return chosen


@torch.inference_mode()
def benchmark(stages,heads,ds,weight):
    tag=ds.dataset_name+'_322'
    old=graph.PUBLIC/tag
    if s.verify(old)['data']!=s.retrieval.metadata(ds):
        raise ValueError('Public dataset identity changed')
    base=np.empty((len(ds),12288),np.float32)
    assert s.retrieval.load_shards(old/'boq',len(ds),base)==len(ds)
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    banks={k:np.empty((len(ds),128),np.float32) for k in ARMS}
    batch=64
    todo=[]
    for start in range(0,len(ds),batch):
        path=folder/f'{start:05}.npz'
        if path.exists():
            with np.load(path) as saved:
                for k in ARMS:
                    banks[k][start:start+batch]=saved[k]
        else:
            todo.extend(range(start,min(start+batch,len(ds))))
    for images,indices in DataLoader(Subset(ds,todo),batch_size=batch,num_workers=3):
        start=int(indices[0])
        n=len(indices)
        assert indices.tolist()==list(range(start,start+n))
        buf=encode(stages,heads,images)
        torch.testing.assert_close(buf['base'],torch.from_numpy(base[start:start+n]),atol=2e-5,rtol=1e-4)
        path=folder/f'{start:05}.npz'
        with path.with_suffix('.tmp').open('wb') as f:
            np.savez(f,**{k:buf[k].numpy() for k in ARMS})
        path.with_suffix('.tmp').replace(path)
        for k in ARMS:
            banks[k][start:start+n]=buf[k].numpy()
        if start%2048==0:
            print('ENCODE',tag,start,len(ds),flush=True)
    values={k:torch.from_numpy(v).cuda() for k,v in dict(base=base,**banks).items()}
    n=ds.num_references
    outcomes={}
    for start in range(n,len(ds),64):
        truth=ds.ground_truth[start-n:start-n+64]
        sims={k:v[start:start+64]@v[:n].T for k,v in values.items()}
        for k in ARMS:
            for label,w in [('solo',1.),('cal',weight),('fixed',.05)]:
                name=k+'_'+label
                outcomes.setdefault(name,[]).extend(hits((1-w)*sims['base']+w*sims[k],truth))
        outcomes.setdefault('base',[]).extend(hits(sims['base'],truth))
    assert outcomes['base']==s.read(old/'boq.json')['outcomes']
    def summarize(rows):
        return {k:dict(correct=sum(v),paired=s.exact_paired(rows['base'],v)) for k,v in rows.items()}
    result=summarize(outcomes)
    if tag.startswith('pitts'):
        subset=s.audit_query_subset()
        result['yaw']=summarize({k:[row[i] for i in subset] for k,row in outcomes.items()})
    s.write(folder/'outcomes.json',outcomes)
    s.write(OUT/(tag+'.json'),result)
    print('EVAL',tag,{k:sum(v) for k,v in outcomes.items()},flush=True)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(5)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=s.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                                          '--format=csv,noheader,nounits'],text=True))
        if free<4800 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise RuntimeError(f'GPU memory or identity mismatch: {free}')
        torch.cuda.set_per_process_memory_fraction(.16)
        args=s.rules.settings(True)
        data,cache,source=s.rules.context(args)
        train=source['config']['schedule'][:BATCHES]
        used={p for batch in train for p in batch}
        remaining=sorted(set(range(len(cache['train_indices'])))-used)
        cal=np.random.default_rng(SEED).choice(remaining,512,replace=False).reshape(-1,16).tolist()
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),train=train,cal=cal,
            steps=STEPS,weights=list(WEIGHTS),seed=SEED,model=s.sha(s.budget.ARM/'completed.json')),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        model=s.intervention.build(args,torch.device('cuda'))
        before=tensor_hash(model)
        stages=Stages(model)
        def loader(schedule):
            return s.PlaceBatches(data,cache['train_indices'],schedule)
        heads=fit(stages,loader(train))
        weight=calibrate(stages,heads,loader(cal))
        print('CALIBRATED',weight,flush=True)
        for ds in s.retrieval.benchmark_datasets(322):
            benchmark(stages,heads,ds,weight)
        assert before==tensor_hash(model)
        s.seal(OUT)
        s.verify(OUT)


if __name__=='__main__':
    main()
