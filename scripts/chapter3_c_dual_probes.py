"""Capacity-matched two-branch retrieval probes on frozen A+B stages."""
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
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_stage_probes as single

s, graph = single.s, single.graph
hits, WEIGHTS = single.hits, single.WEIGHTS
OUT = Path('logs/chapter3_c_dual_probes_v1')
ROUTES = dict(mixed=('h1','h2'), h1pair=('h1','h1'), h2pair=('h2','h2'), finalpair=('final','final'))
ARMS = tuple(ROUTES)


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = single.Probe(128)
        self.right = single.Probe(128)
        self.merge = nn.Linear(256,256)

    def forward(self,left,right):
        both=torch.cat((self.left(left),self.right(right)),dim=1)
        return F.normalize(self.merge(both),dim=1)


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        # Retain the leading training-only PCA subspace of the wider final map.
        self.register_buffer('basis',torch.zeros(128,768,1,1))
        self.register_buffer('mean',torch.zeros(1,768,1,1))
        self.models=nn.ModuleDict()
        for name in ARMS:
            torch.manual_seed(single.SEED)
            self.models[name]=Dual()

    def maps(self,maps):
        return dict(h1=maps['h1'].float(), h2=maps['h2'].float(),
                    final=F.conv2d(maps['final'].float()-self.mean,self.basis))

    def descriptor(self,name,maps):
        a,b=ROUTES[name]
        return self.models[name](maps[a],maps[b])


def fit(paths,contract):
    heads=Heads().cuda()
    checkpoint=OUT/'heads.pt'
    if checkpoint.exists():
        heads.load_state_dict(torch.load(checkpoint,weights_only=True))
        return heads.eval()
    samples=[]
    for i,path in enumerate(paths):
        row=torch.load(path,mmap=True,weights_only=True)
        assert row['labels'].tolist()==np.repeat(contract['train'][i],4).tolist()
        samples.append(row['maps']['final'][:,:,::5,::5].permute(0,2,3,1).reshape(-1,768).float())
    x=torch.cat(samples).cuda()
    mean=x.mean(0)
    centered=x-mean
    eigen,basis=torch.linalg.eigh(centered.T@centered)
    heads.basis.copy_(basis[:,-128:].T[:,:,None,None])
    heads.mean.copy_(mean[None,:,None,None])
    counts={k:sum(p.numel() for p in h.parameters()) for k,h in heads.models.items()}
    assert len(set(counts.values()))==1
    s.write(OUT/'design.json',dict(parameters=counts,pca_fraction=float(eigen[-128:].sum()/eigen.sum())))
    del x,centered,samples
    opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    lossfn=s.VPRLossFunction()
    for step in range(single.STEPS):
        row=torch.load(paths[step%len(paths)],weights_only=True)
        maps=heads.maps({k:v.cuda() for k,v in row['maps'].items()})
        opt.zero_grad(set_to_none=True)
        for name in ARMS:
            desc=torch.cat([heads.descriptor(name,{k:v[i:i+8] for k,v in maps.items()})
                            for i in range(0,len(row['labels']),8)])
            loss=s.gps_filtered_retrieval(lossfn,desc,row['labels'].cuda(),row['coords'].numpy())
            if not loss.isfinite():
                raise ValueError('Nonfinite training loss')
            loss.backward()
        opt.step()
    s.readout.atomic_save(checkpoint,heads.state_dict())
    print('TRAINED',counts,flush=True)
    return heads.eval()


@torch.inference_mode()
def encode(stages,heads,images):
    buf={k:[] for k in ('base',*ARMS)}
    for chunk in images.split(4):
        raw=stages(chunk.cuda())
        buf['base'].append(stages.model.readout(raw['final']).cpu())
        maps=heads.maps({k:v.half() for k,v in raw.items()})
        for name in ARMS:
            buf[name].append(heads.descriptor(name,maps).cpu())
    return {k:torch.cat(v) for k,v in buf.items()}


def calibrate(stages,heads,batcher,*,arms=ARMS,encoder=encode,output=OUT):
    banks=[]
    coords=[]
    for images,_,c in DataLoader(batcher,batch_size=None,num_workers=2):
        banks.append(encoder(stages,heads,images))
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
               for w in WEIGHTS] for k in arms}
    # One common weight, maximize total correct over arms. Prefer smaller weights on ties.
    chosen=WEIGHTS[int(np.argmax(np.sum(list(counts.values()),axis=0)))]
    s.write(output/'calibration.json',dict(queries=len(q),counts=counts,weight=chosen))
    return chosen


@torch.inference_mode()
def benchmark(stages,heads,ds,weight,*,arms=ARMS,encoder=encode,output=OUT,dim=128,extra_weights=()):
    tag=ds.dataset_name+'_322'
    old=graph.PUBLIC/tag
    if s.verify(old)['data']!=s.retrieval.metadata(ds):
        raise ValueError('Public dataset identity changed')
    base=np.empty((len(ds),12288),np.float32)
    assert s.retrieval.load_shards(old/'boq',len(ds),base)==len(ds)
    folder=output/tag
    folder.mkdir(exist_ok=True)
    banks={k:np.empty((len(ds),dim),np.float32) for k in arms}
    batch=64
    todo=[]
    for start in range(0,len(ds),batch):
        path=folder/f'{start:05}.npz'
        if path.exists():
            with np.load(path) as saved:
                for k in arms:
                    banks[k][start:start+batch]=saved[k]
        else:
            todo.extend(range(start,min(start+batch,len(ds))))
    for images,indices in DataLoader(Subset(ds,todo),batch_size=batch,num_workers=3):
        start=int(indices[0])
        n=len(indices)
        assert indices.tolist()==list(range(start,start+n))
        buf=encoder(stages,heads,images)
        torch.testing.assert_close(buf['base'],torch.from_numpy(base[start:start+n]),atol=2e-5,rtol=1e-4)
        path=folder/f'{start:05}.npz'
        with path.with_suffix('.tmp').open('wb') as f:
            np.savez(f,**{k:buf[k].numpy() for k in arms})
        path.with_suffix('.tmp').replace(path)
        for k in arms:
            banks[k][start:start+n]=buf[k].numpy()
        if start%2048==0:
            print('ENCODE',tag,start,len(ds),flush=True)
    values={k:torch.from_numpy(v).cuda() for k,v in dict(base=base,**banks).items()}
    n=ds.num_references
    outcomes={}
    for start in range(n,len(ds),64):
        truth=ds.ground_truth[start-n:start-n+64]
        sims={k:v[start:start+64]@v[:n].T for k,v in values.items()}
        for k in arms:
            for label,w in [('solo',1.),('cal',weight),('fixed',.05),*extra_weights]:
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
    s.write(output/(tag+'.json'),result)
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
            raise RuntimeError(f'GPU check failed: {free}')
        torch.cuda.set_per_process_memory_fraction(.16)
        old=s.verify(single.OUT)
        paths=[single.OUT/'train'/f'{i:03}.pt' for i in range(single.BATCHES)]
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(single.OUT/'completed.json'),
            train_shards=[s.sha(p) for p in paths],steps=single.STEPS,dim=256,
            routes={k:list(v) for k,v in ROUTES.items()}),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        heads=fit(paths,old)
        args=s.rules.settings(True)
        data,cache,source=s.rules.context(args)
        assert source['config']['schedule'][:single.BATCHES]==old['train']
        model=s.intervention.build(args,torch.device('cuda'))
        before=single.tensor_hash(model)
        stages=single.Stages(model)
        weight=calibrate(stages,heads,s.PlaceBatches(data,cache['train_indices'],old['cal']))
        print('CALIBRATED',weight,flush=True)
        for ds in s.retrieval.benchmark_datasets(322):
            benchmark(stages,heads,ds,weight,dim=256,extra_weights=[('onepct',.01)])
            tag=ds.dataset_name+'_322'
            rows=s.read(OUT/tag/'outcomes.json')
            groups={'all':rows}
            if tag.startswith('pitts'):
                ix=s.audit_query_subset()
                groups['yaw']={k:[v[i] for i in ix] for k,v in rows.items()}
            s.write(OUT/(tag+'_paired.json'),{g:{level:{k:s.exact_paired(r[k+'_'+level],r['mixed_'+level])
                    for k in ARMS if k!='mixed'} for level in ('cal','fixed','onepct','solo')}
                    for g,r in groups.items()})
        assert before==single.tensor_hash(model)
        s.seal(OUT)
        s.verify(OUT)


if __name__=='__main__':
    main()


