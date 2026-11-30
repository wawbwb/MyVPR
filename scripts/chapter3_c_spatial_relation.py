"""Frozen A1+B with matched pointwise, spatial and shuffled-coordinate C heads."""

import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts import chapter3_overlap_readout as shared
from src.models.chapter3_spatial_relation import SpatialRelationCorrection
from scripts.train_hcen_vpr import tensor_hash

OUT=Path('logs/chapter3_c_spatial_relation_v1')
ARMS=('boq','channel','spatial','shuffled')
BATCHES,STEPS,MICROBATCH=64,256,8


@torch.inference_mode()
def enhanced(model,images):
    layers=shared.selected_features(model,images)
    last=layers[-1]
    _,_,residual=model.neck(layers)
    allocated=shared.budget.allocate(last*(1-4e-6),residual,torch.ones_like(residual[:,0]))
    return (last+allocated).contiguous()


def heads_for(device):
    torch.manual_seed(shared.readout.SEED)
    head=SpatialRelationCorrection('channel').to(device)
    heads={arm:copy.deepcopy(head) for arm in ARMS[1:]}
    for arm,item in heads.items():
        item.mode=arm
    return heads


@torch.inference_mode()
def cache(model,data,indices,schedule,workers):
    folder=OUT/'training_cache'
    folder.mkdir(exist_ok=True)
    loader=DataLoader(shared.PlaceBatches(data,indices,schedule),batch_size=None,num_workers=workers)
    paths=[]
    for i,(images,labels,coords) in enumerate(loader):
        path,marker=folder/f'{i:04d}.pt',folder/f'{i:04d}.json'
        if marker.exists():
            if shared.sha(path)!=shared.read(marker)['sha256']:
                raise ValueError('Training feature cache changed')
        else:
            features,base=[],[]
            for part in images.cuda().split(4):
                value=enhanced(model,part)
                features.append(value.cpu())
                base.append(model.readout(value).cpu())
            shared.readout.atomic_save(path,dict(features=torch.cat(features),base=torch.cat(base),
                                               labels=labels,coords=coords))
            shared.write(marker,dict(sha256=shared.sha(path)))
        paths.append(path)
        shared.write(OUT/'progress.json',dict(phase='training_cache',batches=i+1,total=len(schedule)))
        if (i+1)%8==0:
            print('CACHE',i+1,len(schedule),flush=True)
    return paths


def descriptors(model,head,features):
    outputs,norms=[],[]
    for part in features.split(MICROBATCH):
        value,delta=head(part)
        outputs.append(model.readout(value.contiguous()))
        norms.append(delta.flatten(1).norm(dim=1)/part.flatten(1).norm(dim=1).clamp_min(1e-8))
    return torch.cat(outputs),torch.cat(norms)


def fit(model,paths,heads):
    final=OUT/'readout.pt'
    if final.exists():
        if shared.sha(final)!=shared.read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Fitted C checkpoint changed')
        weights=torch.load(final,map_location='cpu',weights_only=True)
        for arm,head in heads.items():
            head.load_state_dict(weights[arm])
        return
    start,trace=0,{arm:[] for arm in heads}
    optimizers={arm:torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=0.) for arm,head in heads.items()}
    checkpoint=OUT/'checkpoint.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['contract']!=shared.sha(OUT/'contract.json'):
            raise ValueError('Training state contract changed')
        start,trace=state['step'],state['trace']
        for arm,head in heads.items():
            head.load_state_dict(state['models'][arm])
            optimizers[arm].load_state_dict(state['optimizers'][arm])
    lossfn=shared.VPRLossFunction()
    for step in range(start,STEPS):
        payload=torch.load(paths[step%BATCHES],map_location='cpu',weights_only=True)
        features=payload['features'].cuda()
        for arm,head in heads.items():
            opt=optimizers[arm]
            opt.zero_grad(set_to_none=True)
            desc,norm=descriptors(model,head,features)
            if step==0:
                torch.testing.assert_close(desc,payload['base'].cuda(),rtol=1e-5,atol=1e-6)
                if bool(norm.any()):
                    raise ValueError('Zero C changed the A1+B features')
            loss=shared.gps_filtered_retrieval(lossfn,desc,payload['labels'].cuda(),payload['coords'].numpy())
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite spatial C loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            trace[arm].append(dict(loss=float(loss.detach()),relative_update=float(norm.detach().mean()),
                                   capped_fraction=float((norm.detach()>=.025-1e-6).float().mean())))
        if (step+1)%16==0:
            shared.readout.atomic_save(checkpoint,dict(step=step+1,trace=trace,
                contract=shared.sha(OUT/'contract.json'),models={a:h.state_dict() for a,h in heads.items()},
                optimizers={a:o.state_dict() for a,o in optimizers.items()}))
            shared.write(OUT/'progress.json',dict(phase='training',steps=step+1,total=STEPS))
            print('TRAIN',step+1,STEPS,flush=True)
    tmp=final.with_suffix('.pt.tmp')
    torch.save({a:h.state_dict() for a,h in heads.items()},tmp)
    shared.write(OUT/'training_summary.json',dict(trace=trace,checkpoint_sha256=shared.sha(tmp)))
    tmp.replace(final)


@torch.inference_mode()
def describe(model,projection,heads,images):
    base,outputs,norms=[],{a:[] for a in heads},[]
    for part in images.cuda().split(4):
        features=enhanced(model,part)
        original=model.readout(features)
        base.append(original.cpu().numpy())
        current=[]
        for arm,head in heads.items():
            value,delta=head(features)
            result=model.readout(value.contiguous())
            outputs[arm].append(result.cpu().numpy())
            current.append((result-original).norm(dim=1).cpu().numpy())
        norms.append(np.stack(current,axis=1))
    return [np.concatenate(base)]+[np.concatenate(outputs[a]) for a in heads],np.concatenate(norms)


def comparisons(rows):
    return dict(counts={a:sum(v['outcomes']) for a,v in rows.items()},
        recall={a:v['recall'] for a,v in rows.items()},
        spatial_vs={a:shared.exact_paired(rows[a]['outcomes'],rows['spatial']['outcomes'])
                    for a in ('boq','channel','shuffled')})


def evaluate(model,heads,args):
    reader=shared.readout
    reader.OUT,reader.ARMS=OUT,ARMS
    reader.describe,reader.pair_results=describe,comparisons
    for head in heads.values():
        head.eval()
    results={f'{ds.dataset_name}_322':reader.public_benchmark(model,None,heads,ds,322,args.workers)
             for ds in shared.retrieval.benchmark_datasets(322)}
    subset=shared.audit_query_subset()
    rows={a:shared.read(OUT/'pitts30k-val_322'/f'{a}.json')['outcomes'] for a in ARMS}
    rows={a:[v[i] for i in subset] for a,v in rows.items()}
    subgroup=dict(queries=len(subset),counts={a:sum(v) for a,v in rows.items()},
        spatial_vs={a:shared.exact_paired(rows[a],rows['spatial']) for a in ('boq','channel','shuffled')})
    shared.write(OUT/'comparison.json',dict(metrics=results,pitts_yaw_subset=subgroup,exploratory=True))


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                                         '--format=csv,noheader,nounits'],text=True).strip())
        if free<14336 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected configured GPU with 14 GiB free, actual free={free} MiB')
        torch.cuda.set_per_process_memory_fraction(.5,0)
        args=shared.rules.settings(True)
        data,source_cache,source=shared.rules.context(args)
        schedule=source['config']['schedule'][:BATCHES]
        heads=heads_for('cuda')
        counts={a:sum(p.numel() for p in h.parameters()) for a,h in heads.items()}
        if len(set(counts.values()))!=1:
            raise ValueError('C control parameter counts differ')
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),
            model_code=shared.code_hash(ROOT/'src/models/chapter3_spatial_relation.py'),
            a1=shared.sha(shared.budget.ARM/'completed.json'),
            b=shared.sha(shared.readout.B_REFERENCE/'completed.json'),schedule=schedule,
            batches=BATCHES,steps=STEPS,parameters=counts,arms=list(ARMS),
            cap=.025,width=128,nodes=16,seed=shared.readout.SEED),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        print('GPU ready',free,'MiB; matched parameters',counts,flush=True)
        model=shared.intervention.build(args,torch.device('cuda'))
        frozen_hash=tensor_hash(model)
        paths=cache(model,data,source_cache['train_indices'],schedule,args.workers)
        fit(model,paths,heads)
        if tensor_hash(model)!=frozen_hash or any(p.grad is not None for p in model.parameters()):
            raise ValueError('Frozen A1+B or official BoQ changed')
        evaluate(model,heads,args)
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
