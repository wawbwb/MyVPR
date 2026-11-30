"""Measure frozen A1+B sensitivity to fixed photometric query perturbations."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

from scripts import chapter3_c_spatial_relation as anchor
from src.slgd_hard_protocol import distance_metres

shared=anchor.shared
SOURCE=Path('logs/chapter3_c_reliability_v1')
OUT=Path('logs/chapter3_c_appearance_screen_v2')
CONDITIONS=('clean','brightness','contrast','color','combined')
PLACES,SEED=256,905


def perturb(images,condition):
    if condition=='clean':
        return images
    mean=images.new_tensor([.485,.456,.406])[None,:,None,None]
    std=images.new_tensor([.229,.224,.225])[None,:,None,None]
    rgb=(images*std+mean).clamp(0,1)
    luminance=lambda x: (x*x.new_tensor([.2989,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    if condition in ('brightness','combined'):
        rgb=rgb*(.65 if condition=='brightness' else .55)
    if condition in ('contrast','combined'):
        gray=luminance(rgb).mean((2,3),keepdim=True)
        rgb=gray+.65*(rgb-gray)
    if condition in ('color','combined'):
        gray=luminance(rgb)
        rgb=gray+.5*(rgb-gray)
        rgb=rgb*rgb.new_tensor([1.15,.95,.80])[None,:,None,None]
    if condition not in CONDITIONS:
        raise ValueError('Unknown appearance condition')
    return (rgb.clamp(0,1)-mean)/std


def load_reference(plan):
    count=plan['rows']
    features=np.empty((count,12288),np.float32)
    coords=np.empty((count,2),np.float64)
    seen=np.zeros(count,bool)
    for f in sorted((SOURCE/'gsv_cache').glob('*.pt')):
        row=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
        ids=row['indices'].numpy()
        if seen[ids].any():
            raise ValueError('Duplicate GSV rows')
        features[ids]=row['base'].numpy()
        coords[ids]=row['coords'].numpy()
        seen[ids]=True
    if not seen.all() or not np.isfinite(features).all():
        raise ValueError('Incomplete GSV reference descriptors')
    shared.retrieval.validate_array(features,len(features))
    return features,coords


@torch.inference_mode()
def encode(model,data,plan,chosen):
    query_rows=np.asarray(plan['query_rows'])
    population=set(query_rows.tolist())
    places=Subset(shared.readout.PlannedPlaces(data,plan),chosen)
    loader=DataLoader(places,batch_size=4,num_workers=4,collate_fn=shared.readout.collate)
    folder=OUT/'query_cache'
    folder.mkdir(exist_ok=True)
    values={name:[] for name in CONDITIONS}
    identities=[]
    for batch,(images,ids,_) in enumerate(loader):
        keep=torch.tensor([int(i) in population for i in ids],dtype=torch.bool)
        images,ids=images[keep],ids[keep]
        path=folder/f'{batch:04d}.pt'
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if not torch.equal(ids,saved['rows']):
                raise ValueError('Screening query identity changed')
        else:
            images=F.interpolate(images.cuda(),(322,322),mode='bicubic',align_corners=False,antialias=True)
            saved=dict(rows=ids,descriptors={})
            for condition in CONDITIONS:
                parts=[]
                for part in perturb(images,condition).split(4):
                    parts.append(model.readout(anchor.enhanced(model,part)).cpu())
                saved['descriptors'][condition]=torch.cat(parts)
            shared.readout.atomic_save(path,saved)
        identities.extend(ids.tolist())
        for name in CONDITIONS:
            values[name].append(saved['descriptors'][name].numpy())
        if (batch+1)%8==0:
            shared.write(OUT/'progress.json',dict(phase='appearance_queries',places=(batch+1)*4,total=PLACES))
            print('ENCODE', (batch+1)*4,PLACES,flush=True)
    return np.asarray(identities),{name:np.concatenate(parts) for name,parts in values.items()}


@torch.inference_mode()
def evaluate(base,coords,plan,rows,descriptors):
    q=np.asarray(plan['query_rows'])
    g=np.asarray(plan['gallery_rows'])
    lookup={int(row):i for i,row in enumerate(q)}
    source_indices=np.asarray([lookup[int(row)] for row in rows])
    positive=np.asarray(plan['positive_gallery_indices'])[source_indices]
    groups=np.asarray(plan['query_place_groups'])[source_indices]
    bank=torch.from_numpy(base[g]).cuda()
    reference=torch.from_numpy(base[rows])
    torch.testing.assert_close(torch.from_numpy(descriptors['clean']),reference,atol=1e-6,rtol=1e-5)
    archived=np.load(SOURCE.with_name('chapter3_c_reliability_inputs_v1.npz'),allow_pickle=False)['candidates'][source_indices]
    outcomes,metrics={},{}
    for condition in CONDITIONS:
        predictions=[]
        positive_scores,negative_scores=[],[]
        for start in range(0,len(rows),64):
            sl=slice(start,start+64)
            scores=torch.from_numpy(descriptors[condition][sl]).cuda()@bank.T
            allowed=distance_metres(coords[rows[sl]],coords[g])>=25.
            allowed[np.arange(len(rows[sl])),positive[sl]]=True
            scores.masked_fill_(~torch.from_numpy(allowed).cuda(),-torch.inf)
            predictions.extend(scores.topk(20,dim=1).indices.cpu().tolist())
            pos=scores[torch.arange(len(scores),device='cuda'),torch.from_numpy(positive[sl]).cuda()]
            scores[torch.arange(len(scores),device='cuda'),torch.from_numpy(positive[sl]).cuda()]=-torch.inf
            positive_scores.extend(pos.cpu().tolist())
            negative_scores.extend(scores.max(dim=1).values.cpu().tolist())
        predictions=np.asarray(predictions)
        if condition=='clean' and not np.array_equal(predictions[:,:5],archived):
            raise ValueError('Clean screening candidates differ from the archived A1+B retrieval')
        hits=predictions==positive[:,None]
        outcomes[condition]=hits[:,0].tolist()
        distance=np.linalg.norm(descriptors[condition]-descriptors['clean'],axis=1)
        metrics[condition]=dict(correct=int(hits[:,0].sum()),queries=len(rows),
            recall=[float(hits[:,:k].any(1).mean()) for k in (1,5,10,20)],
            descriptor_l2_mean=float(distance.mean()),
            descriptor_l2_quantiles=np.quantile(distance,[.5,.9,.99]).tolist(),
            mean_margin=float((np.asarray(positive_scores)-negative_scores).mean()),
            predictions=predictions.tolist(),outcomes=outcomes[condition])
        shared.write(OUT/f'{condition}.json',metrics[condition])
    rng=np.random.default_rng(SEED)
    unique=np.unique(groups)
    resamples=rng.integers(0,len(unique),(2000,len(unique)))
    result={}
    for condition in CONDITIONS:
        row=metrics[condition]
        delta=np.asarray(outcomes[condition],int)-np.asarray(outcomes['clean'],int)
        grouped=np.asarray([delta[groups==p].mean() for p in unique])
        result[condition]={key:row[key] for key in ('correct','queries','recall','descriptor_l2_mean','mean_margin')}
        result[condition]['vs_clean']=shared.exact_paired(outcomes['clean'],outcomes[condition])
        result[condition]['grouped_delta_r1_pp_interval']=(100*np.quantile(grouped[resamples].mean(1),[.025,.975])).tolist()
    shared.write(OUT/'comparison.json',dict(places=len(unique),queries=len(rows),gallery=len(g),
        conditions=result,scope='Fixed synthetic photometric query perturbations against the same clean full GSV gallery'))
    print('RESULT', {name:dict(correct=r['correct'],l2=r['descriptor_l2_mean'],delta=r['vs_clean']['net'])
                     for name,r in result.items()},flush=True)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    # Match the historical GSV gallery encoding, which retained the cuDNN default.
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free<4096 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected established GPU and 4 GiB free, actual {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.2,0)
        args=shared.rules.settings(True)
        data,_,source=shared.rules.context(args)
        plan=source['config']['plan']
        if shared.read(SOURCE/'contract.json')['plan']!=plan:
            raise ValueError('GSV reference plan changed')
        chosen=sorted(np.random.default_rng(SEED).choice(len(plan['query_places']),PLACES,replace=False).tolist())
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),conditions=list(CONDITIONS),
            selected_places=chosen,source=shared.sha(SOURCE/'completed.json'),
            a1=shared.sha(shared.budget.ARM/'completed.json'),seed=SEED,cudnn_allow_tf32=True,
            perturbation=dict(brightness=.65,contrast=.65,saturation=.5,color_gains=[1.15,.95,.8],
                              combined_brightness=.55)),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        print('GPU ready',free,'MiB; diagnostic places',PLACES,flush=True)
        base,coords=load_reference(plan)
        model=shared.intervention.build(args,torch.device('cuda'))
        rows,descriptors=encode(model,data,plan,chosen)
        evaluate(base,coords,plan,rows,descriptors)
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
