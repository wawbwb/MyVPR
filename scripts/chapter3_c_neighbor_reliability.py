"""Train-only edge reliability and matched database-neighborhood gate controls."""

import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import chapter3_c_database_graph as fixed
from src.slgd_hard_protocol import distance_metres

shared=fixed.shared
FIXED_SOURCE=fixed.OUT
SOURCE=Path('logs/chapter3_c_metric_projection_v1')
OUT=Path('logs/chapter3_c_neighbor_reliability_v1')
ENTRY_FILE=Path(__file__)
GATE_MODE='retained_mass'
LENGTH,STEPS,SEED=.05,512,42
FEATURES=('cosine','gap_from_first','rank','reciprocal','reverse_rank',
          'neighbor_density','neighbor_reciprocal_degree','shared_neighbor_fraction')


def edge_features(ids,scores):
    n,k=ids.shape
    reverse=ids[ids]==np.arange(n)[:,None,None]
    mutual=reverse.any(axis=-1)
    reverse_rank=np.where(mutual,reverse.argmax(axis=-1)/(k-1),1.)
    overlap=(ids[:,None,:,None]==ids[ids][:,:,None,:]).any(axis=-1).mean(axis=-1)
    values=(scores,scores[:,:1]-scores,np.broadcast_to(np.arange(k)/(k-1),(n,k)),
            mutual.astype(float),reverse_rank,scores.mean(axis=-1)[ids],
            mutual.mean(axis=-1)[ids],overlap)
    return np.stack(values,axis=-1).astype(np.float32),mutual


class EdgeReliability(nn.Module):
    def __init__(self,mean,std,linear=False):
        super().__init__()
        self.register_buffer('mean',mean.clone())
        self.register_buffer('std',std.clone())
        self.linear=linear
        self.network=(nn.Linear(1,1) if linear else nn.Sequential(
            nn.Linear(len(FEATURES),64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1)))

    def forward(self,features):
        values=(features-self.mean)/self.std
        return self.network(values[...,:1] if self.linear else values).squeeze(-1)


def classifier_metrics(probability,labels,threshold):
    truth=labels.astype(bool)
    predicted=probability>=threshold
    tp=int((truth&predicted).sum())
    fp=int((~truth&predicted).sum())
    fn=int((truth&~predicted).sum())
    return dict(edges=len(labels),positives=int(truth.sum()),true_positive=tp,false_positive=fp,
                precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))


def fit_classifiers():
    path=OUT/'reliability.pt'
    if path.exists():
        if shared.sha(path)!=shared.read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Edge reliability checkpoint changed')
        stored=torch.load(path,map_location='cpu',weights_only=True)
        models={}
        for name,state in stored['models'].items():
            model=EdgeReliability(stored['mean'],stored['std'],name=='cosine')
            model.load_state_dict(state)
            models[name]=model.cuda().eval()
        return models,stored['thresholds']
    source=SOURCE/'training_bank.pt'
    if shared.sha(source)!=shared.read(SOURCE/'training_bank.json')['sha256']:
        raise ValueError('Frozen GSV training descriptors changed')
    data=torch.load(source,map_location='cpu',weights_only=True)
    places=len(data['values'])//4
    order=np.random.default_rng(SEED).permutation(places)
    splits=dict(train=order[:int(.6*places)],calibration=order[int(.6*places):int(.8*places)],
                validation=order[int(.8*places):])
    samples={}
    # Each partition builds its own graph. Both endpoints stay within its place split.
    for name,selected in splits.items():
        selected=np.sort(selected)
        rows=np.asarray([4*p+view for p in selected for view in (2,3)])
        vectors=data['values'][rows].cuda()
        folder=OUT/f'edge_{name}'
        folder.mkdir(exist_ok=True)
        ids,scores=fixed.graph(vectors,folder)
        inputs,mutual=edge_features(ids,scores)
        labels=np.repeat(selected,2)
        positive=labels[:,None]==labels[ids]
        coordinates=data['coords'][rows].numpy()
        distance=np.empty(ids.shape,np.float64)
        for start in range(0,len(ids),128):
            flat=ids[start:start+128].reshape(-1)
            pairs=distance_metres(coordinates[start:start+128],coordinates[flat])
            row=np.arange(len(ids[start:start+128]))[:,None]
            column=np.arange(len(flat)).reshape(-1,ids.shape[1])
            distance[start:start+128]=pairs[row,column]
        known=positive | (distance>=25.)
        # Fit the edge predictor where the aggregation protocol permits messages.
        keep=known&mutual
        samples[name]=(inputs[keep],positive[keep].astype(np.float32))
        print('EDGES',name,len(samples[name][1]),'positive',int(samples[name][1].sum()),flush=True)
    mean=torch.from_numpy(samples['train'][0].mean(axis=0))
    std=torch.from_numpy(samples['train'][0].std(axis=0).clip(1e-5))
    inputs=torch.from_numpy(samples['train'][0]).cuda()
    labels=torch.from_numpy(samples['train'][1]).cuda()
    models,thresholds,summary={},{},{}
    for name in ('cosine','graph'):
        torch.manual_seed(SEED)
        model=EdgeReliability(mean,std,name=='cosine').cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        rng=torch.Generator().manual_seed(SEED)
        for step in range(STEPS):
            ids=torch.randint(len(inputs),(512,),generator=rng).cuda()
            optimizer.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(model(inputs[ids]),labels[ids])
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite reliability loss')
            loss.backward()
            optimizer.step()
        model.eval()
        probabilities={}
        with torch.no_grad():
            for key,(x,y) in samples.items():
                probabilities[key]=model(torch.from_numpy(x).cuda()).sigmoid().cpu().numpy()
        calibration=samples['calibration'][1]
        candidates=[.3,.5,.7,.9]
        threshold=max(candidates,key=lambda t:(classifier_metrics(probabilities['calibration'],calibration,t)['f1'],t))
        summary[name]={key:classifier_metrics(probabilities[key],y,threshold) for key,(x,y) in samples.items()}
        thresholds[name]=threshold
        models[name]=model
        print('FIT',name,'threshold',threshold,'validation',summary[name]['validation'],flush=True)
    stored=dict(models={a:h.state_dict() for a,h in models.items()},mean=mean,std=std,thresholds=thresholds)
    shared.readout.atomic_save(path,stored)
    shared.write(OUT/'training_summary.json',dict(checkpoint_sha256=shared.sha(path),
        metrics=summary,thresholds=thresholds,partition_places={k:len(v) for k,v in splits.items()},
        label_scope='Same GSV place ID positives, geographically separated negatives; not verified overlap'))
    return models,thresholds


@torch.inference_mode()
def learned_direction(database,ids,scores,mutual,probability,threshold,common,fallback):
    prior=torch.from_numpy(scores).cuda()/fixed.TEMPERATURE
    support=torch.from_numpy(mutual).cuda()
    prior=prior.masked_fill(~support,-torch.inf)
    prior=torch.where(support.any(dim=1,keepdim=True),prior,torch.zeros_like(prior)).softmax(dim=1)
    reliability=torch.from_numpy(probability).cuda()
    accepted=support&(reliability>=threshold)
    mass=(prior*reliability*accepted).sum(dim=1)
    weights=prior*reliability*accepted
    if GATE_MODE=='conditional_confidence':
        mass=(weights*reliability).sum(dim=1)/weights.sum(dim=1).clamp_min(1e-8)
    weights=weights/weights.sum(dim=1,keepdim=True).clamp_min(1e-8)
    direction=fallback.copy()
    confidence=mass.cpu().numpy()
    for start in range(0,len(database),128):
        end=min(start+128,len(database))
        z=database[start:end]
        pooled=(weights[start:end,:,None]*database[torch.from_numpy(ids[start:end]).cuda()]).sum(dim=1)
        tangent=pooled-z*((pooled*z).sum(dim=1,keepdim=True)/z.square().sum(dim=1,keepdim=True))
        tangent=tangent-z*((tangent*z).sum(dim=1,keepdim=True)/z.square().sum(dim=1,keepdim=True))
        valid=(tangent.norm(dim=1)>1e-5).cpu().numpy() & common[start:end]
        part=F.normalize(tangent,dim=1).cpu().numpy()
        direction[start:end][valid]=part[valid]
        confidence[start:end][~valid]=0
    confidence[~common]=0
    return direction,confidence


@torch.inference_mode()
def evaluate(inputs,models,thresholds):
    tag,values,q,g,gt,archived,coords=inputs
    old=FIXED_SOURCE/tag
    shared.verify(old)
    folder=OUT/tag
    shared.open_contract(folder,dict(parent=shared.sha(OUT/'contract.json'),
        weights=shared.sha(OUT/'reliability.pt'),source=shared.sha(old/'completed.json')),True)
    if (folder/'completed.json').exists():
        shared.verify(folder)
        return shared.read(folder/'comparison.json')
    database=torch.from_numpy(values[g]).cuda()
    queries=torch.from_numpy(values[q]).cuda()
    qc,gc=(None,None) if coords is None else (coords[q],coords[g])
    baseline=fixed.retrieve(queries,database,gt,qc,gc)
    if baseline['outcomes']!=archived:
        raise ValueError('Frozen baseline differs from archived retrieval')
    shared.write(folder/'boq.json',baseline)
    with np.load(old/'graph.npz',allow_pickle=False) as z:
        ids,scores=z['ids'],z['scores']
    inputs_edge,mutual=edge_features(ids,scores)
    old_direction,common,_=fixed.directions(database,ids,scores)
    fallback=old_direction['reciprocal']
    del old_direction
    metrics=dict(boq=baseline)
    for arm in ('ordinary','reciprocal'):
        metrics[f'fixed_{arm}']=shared.read(old/f'{arm}_{LENGTH:g}.json')
    output=torch.empty_like(database)
    diagnostics={}
    for name,model in models.items():
        probability=model(torch.from_numpy(inputs_edge).cuda()).sigmoid().cpu().numpy()
        direction,gate=learned_direction(database,ids,scores,mutual,probability,thresholds[name],common,fallback)
        variants={name:gate}
        if name=='graph':
            valid=np.flatnonzero(common)
            uniform=np.zeros(len(database),np.float32)
            uniform[valid]=gate[valid].mean()
            shuffled=gate.copy()
            shuffled[valid]=gate[np.random.default_rng(SEED).permutation(valid)]
            variants.update(uniform_gate=uniform,shuffled_gate=shuffled)
        diagnostics[name]=dict(mean_gate=float(gate[common].mean()),active_references=int((gate>0).sum()),
            references=len(database),accepted_edge_fraction=float(((probability>=thresholds[name])&mutual).sum()/max(1,mutual.sum())))
        direction_gpu=torch.from_numpy(direction).cuda()
        for arm,gates in variants.items():
            lengths=torch.from_numpy(gates).cuda()*LENGTH
            for z,t,length,y in zip(database.split(256),direction_gpu.split(256),lengths.split(256),output.split(256)):
                cosine=1-length.square()/2
                sine=length*(1-length.square()/4).clamp_min(0).sqrt()
                candidate=F.normalize(cosine[:,None]*z+sine[:,None]*t,dim=1)
                y.copy_(torch.where((length>0)[:,None],candidate,z))
                actual=(y-z).norm(dim=1)
                if float((actual-length).abs().max())>2e-6:
                    raise ValueError('Learned gate displacement differs from intended length')
            metrics[arm]=fixed.retrieve(queries,output,gt,qc,gc)
            shared.write(folder/f'{arm}.json',metrics[arm])
            shared.write(OUT/'progress.json',dict(phase='retrieval',dataset=tag,arm=arm))
            print('EVAL',tag,arm,metrics[arm]['correct'],flush=True)
        del direction_gpu
    result=dict(counts={a:r['correct'] for a,r in metrics.items()},diagnostics=diagnostics,
        graph_vs={a:shared.exact_paired(r['outcomes'],metrics['graph']['outcomes']) for a,r in metrics.items() if a!='graph'})
    shared.write(folder/'comparison.json',result)
    shared.seal(folder)
    return result


def main():
    os.chdir(ROOT)
    if (OUT/'completed.json').exists():
        shared.verify(OUT)
        return
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free<4096 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected established GPU with 4 GiB free, actual {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.16,0)
        shared.verify(FIXED_SOURCE)
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),
            feature_code=shared.code_hash(ENTRY_FILE),gate_mode=GATE_MODE,
            fixed_graph_source=shared.sha(FIXED_SOURCE/'completed.json'),
            training_source=shared.sha(SOURCE/'training_bank.json'),features=list(FEATURES),
            steps=STEPS,max_length=LENGTH,seed=SEED,split=[.6,.2,.2],
            calibration='Choose F1 threshold from 0.3,0.5,0.7,0.9 on training-place calibration split'),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        print('GPU ready',free,'MiB; train-only neighborhood reliability',flush=True)
        fixed.OUT=OUT
        models,thresholds=fit_classifiers()
        fixed.OUT=FIXED_SOURCE
        results={}
        for inputs in fixed.public_banks():
            results[inputs[0]]=evaluate(inputs,models,thresholds)
        inputs=fixed.gsv_bank()
        results[inputs[0]]=evaluate(inputs,models,thresholds)
        subset=shared.audit_query_subset()
        folder=OUT/'pitts30k-val_322'
        names=('boq','cosine','graph','uniform_gate','shuffled_gate')
        rows={a:shared.read(folder/f'{a}.json')['outcomes'] for a in names}
        short={a:[v[i] for i in subset] for a,v in rows.items()}
        shared.write(OUT/'comparison.json',dict(metrics=results,
            yaw_subset=dict(counts={a:sum(v) for a,v in short.items()},
                graph_vs={a:shared.exact_paired(short[a],short['graph']) for a in names if a!='graph'}),
            exploratory=True))
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
