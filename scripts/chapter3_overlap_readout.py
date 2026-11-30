"""Train BoQ slot pooling with real versus shuffled overlap correspondence."""

import argparse
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts import chapter3_boq_context_readout as context
from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_residual_readout as readout
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import PlaceBatches
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.losses.vpr_losses import VPRLossFunction
from src.models.chapter3_boq_value_context import BoQValueContext
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features
from src.slgd_mid_supervision import gps_filtered_retrieval

OUT = Path('logs/chapter3_overlap_readout_v1')
AUDIT = Path('logs/chapter3_viewpoint_failure_audit_v1')
ARMS = ('boq','crop_only','aligned','shuffled')
BATCHES = 64
STEPS = 256
CROP_VIEWS = 8
EDGE = 16
SHIFT = 4
AUX_WEIGHT = .2
FITTED_V1_CODE = 'b374cb5a46ac07231801d4ab7acfced1a455e5c253affff98bf8bf3e4cf4e75b'


@torch.inference_mode()
def frozen(model, projection, images, device):
    desc, packed = [], []
    for part in images.to(device).split(4):
        layers = selected_features(model,part)
        last = layers[-1]
        _,_,residual = model.neck(layers)
        delta = budget.allocate(last*(1-4e-6),residual,torch.ones_like(residual[:,0]))
        desc_i,packed_i = context.boq_state(model.visual.aggregator,
                                              (last+delta).contiguous(),projection)
        desc.append(desc_i)
        packed.append(packed_i)
    return torch.cat(desc),torch.cat(packed)


def crop_pair(images, index):
    if images.shape[-2:] != (280,280):
        raise ValueError('Overlap training expects the existing 20-patch GSV lattice')
    crop = EDGE*14
    offset = SHIFT*14
    center = offset//2
    if index % 2:
        return (images[...,:crop,center:center+crop],
                images[...,offset:,center:center+crop])
    return (images[...,center:center+crop,:crop],
            images[...,center:center+crop,offset:])


def overlap_regions(probability, alternate, vertical):
    shape = (len(probability),EDGE,EDGE,4)
    left,right = probability.view(shape),alternate.view(shape)
    if vertical:
        left,right = left[:,SHIFT:],right[:,:-SHIFT]
    else:
        left,right = left[:,:,SHIFT:],right[:,:,:-SHIFT]
    return left.reshape(len(left),-1,4),right.reshape(len(right),-1,4)


def check_marker(folder,index):
    path = folder/f'{index:04d}.pt'
    if read(folder/f'{index:04d}.json') != dict(batch=index,sha256=sha(path)):
        raise ValueError(f'Cache shard {index} differs')
    return path


def crop_cache(model,projection,data,workers):
    folder = OUT/'crop_cache'
    folder.mkdir(exist_ok=True)
    start = 0
    while (folder/f'{start:04d}.json').exists():
        check_marker(folder,start)
        start += 1
    if start == len(data):
        return folder
    reader = DataLoader(data,batch_size=None,num_workers=workers)
    for i,(images,labels,coords) in enumerate(reader):
        if i < start:
            continue
        images = images[:CROP_VIEWS]
        crops = crop_pair(images,i)
        base,packed = frozen(model,projection,torch.cat(crops),'cpu')
        payload = dict(base=base,packed=packed,labels=labels[:CROP_VIEWS].repeat(2),
                       coords=coords[:CROP_VIEWS].repeat(2,1))
        path = folder/f'{i:04d}.pt'
        readout.atomic_save(path,payload)
        write(folder/f'{i:04d}.json',dict(batch=i,sha256=sha(path)))
        write(OUT/'progress.json',dict(phase='overlapping_crop_cache',batches=i+1,total=len(data)))
        if (i+1)%8==0:
            print('CROPS',i+1,len(data),flush=True)
    return folder


def build_heads(boq,device):
    torch.manual_seed(readout.SEED)
    initial = BoQValueContext(boq, False, context.WIDTH, context.VALUE_CAP)
    return {key:copy.deepcopy(initial).to(device) for key in ARMS[1:]}


def fit(model,crops):
    heads=build_heads(model.visual.aggregator,'cpu')
    optimizers={a:torch.optim.AdamW(h.parameters(),lr=1e-4,weight_decay=0.) for a,h in heads.items()}
    holder=OUT/'checkpoint.pt'
    finished=OUT/'readout.pt'
    if finished.exists():
        if sha(finished)!=read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Fitted context checkpoint changed')
        return
    start=0
    trace={a:[] for a in heads}
    if holder.exists():
        old=torch.load(holder,map_location='cpu',weights_only=True)
        if old['contract']!=sha(OUT/'contract.json'):
            raise ValueError('Checkpoint contract differs')
        start,trace=old['step'],old['trace']
        for a,h in heads.items():
            h.load_state_dict(old['models'][a])
            optimizers[a].load_state_dict(old['optimizers'][a])
    paths=[check_marker(context.CACHE_SOURCE/'training_cache',i) for i in range(BATCHES)]
    lossfn=VPRLossFunction()
    for step in range(start,STEPS):
        index=step%BATCHES
        full=torch.load(paths[index],map_location='cpu',weights_only=True)
        two=torch.load(crops/f'{index:04d}.pt',map_location='cpu',weights_only=True)
        low=two['packed'][:, :EDGE**2*context.WIDTH].reshape(-1,EDGE**2,context.WIDTH)
        rng=torch.Generator().manual_seed(711+index)
        perm=torch.randperm(EDGE*(EDGE-SHIFT),generator=rng)
        for arm,head in heads.items():
            opt=optimizers[arm]
            opt.zero_grad(set_to_none=True)
            original, d0 = head(full['base'],full['local'])
            crop_desc, _ = head(two['base'],two['packed'])
            if step==0:
                torch.testing.assert_close(original,full['base'],atol=1e-6,rtol=1e-6)
                if bool(d0.any()):
                    raise ValueError('Head does not start at the frozen descriptor')
            full_loss=gps_filtered_retrieval(lossfn,original,full['labels'],full['coords'].numpy())
            crop_loss=gps_filtered_retrieval(lossfn,crop_desc,two['labels'],two['coords'].numpy())
            logits=head.pool(head.norm(low)).softmax(dim=-1)
            left,right=overlap_regions(*logits.chunk(2),vertical=bool(index%2))
            if arm=='shuffled':
                right=right[:,perm]
            overlap=(left-right).square().sum(dim=-1).mean()
            retrieval_loss=.75*full_loss+.25*crop_loss
            loss=retrieval_loss if arm=='crop_only' else retrieval_loss+AUX_WEIGHT*overlap
            if not bool(torch.isfinite(loss)):
                raise ValueError('Nonfinite overlap training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            entropy=-(logits.detach()*logits.detach().clamp_min(1e-12).log()).sum(dim=-1).mean()
            trace[arm].append(dict(place_loss=float(retrieval_loss.detach()),
                overlap=float(overlap.detach()),mean_entropy=float(entropy)))
        if (step+1)%16==0:
            write(OUT/'progress.json',dict(phase='overlap_training',steps=step+1,total=STEPS))
            readout.atomic_save(holder,dict(step=step+1,trace=trace,contract=sha(OUT/'contract.json'),
                models={a:h.state_dict() for a,h in heads.items()},
                optimizers={a:o.state_dict() for a,o in optimizers.items()}))
            print('TRAIN',step+1,STEPS,flush=True)
    temp=finished.with_name(finished.name+'.tmp')
    torch.save({a:h.state_dict() for a,h in heads.items()},temp)
    write(OUT/'training_summary.json',dict(steps=STEPS,trace=trace,checkpoint_sha256=sha(temp)))
    temp.replace(finished)
    write(OUT/'progress.json',dict(phase='training_complete'))


def pair_results(metrics):
    return dict(counts={a:sum(x['outcomes']) for a,x in metrics.items()},
        recall={a:x['recall'] for a,x in metrics.items()},
        aligned_vs={a:exact_paired(metrics[a]['outcomes'],metrics['aligned']['outcomes'])
                    for a in ('boq','crop_only','shuffled')})


def audit_query_subset():
    history=read(AUDIT/'pitts30k-val_queries.json')
    subset=[r['query'] for r in history
            if r['highest_scoring_gt_gap'] is not None and r['highest_scoring_gt_gap']>=60]
    if len(subset)!=1305:
        raise ValueError('Predefined Pittsburgh yaw-index subgroup changed')
    return subset


def main(stage, allow_warm_gpu=False):
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify(AUDIT)
        source_cache=read(context.CACHE_SOURCE/'contract.json')
        args=rules.settings(True)
        data,cache,source=rules.context(args)
        schedule=source['config']['schedule'][:BATCHES]
        if schedule!=source_cache['train_schedule'][:BATCHES]:
            raise ValueError('Training batch sequence differs from the old cache')
        subset=audit_query_subset()
        run_code = code_hash(Path(__file__))
        if stage == 'evaluate' and (OUT/'readout.pt').is_file():
            fitted_code = read(OUT/'contract.json')['code']
            if fitted_code == FITTED_V1_CODE:
                run_code = fitted_code
        open_contract(OUT,dict(code=run_code,audit=sha(AUDIT/'completed.json'),
            full_cache=sha(context.CACHE_SOURCE/'contract.json'),a1=sha(budget.ARM/'completed.json'),
            subset=subset,batches=BATCHES,steps=STEPS,crop_edge=EDGE,shift=SHIFT,crop_views=CROP_VIEWS,
            overlap_weight=AUX_WEIGHT,arms=list(ARMS)),True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        if stage in ('prepare','all') and not (OUT/'readout.pt').exists():
            write(OUT/'progress.json',dict(phase='loading_cpu_encoder'))
            model=intervention.build(args,'cpu')
            projection=make_projection(model,'cpu')
            placed=PlaceBatches(data,cache['train_indices'],schedule)
            crops=crop_cache(model,projection,placed,args.workers)
            fit(model,crops)
        if stage in ('evaluate','all'):
            evaluate(args,subset,allow_warm_gpu)


def make_projection(model,device):
    d=model.visual.aggregator.norm_input.normalized_shape[0]
    rng=torch.Generator().manual_seed(readout.SEED)
    return torch.linalg.qr(torch.randn(d,context.WIDTH,generator=rng),mode='reduced').Q.to(device)


def evaluate(args,subset,allow_warm_gpu):
    if not (OUT/'readout.pt').exists():
        raise ValueError('Run preparation before evaluation')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != budget.GPU or torch.cuda.device_count()!=1:
        raise ValueError('Evaluation requires the established CUDA device')
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stats=subprocess.check_output(['nvidia-smi','-i',budget.GPU,'--query-gpu=memory.free,temperature.gpu',
            '--format=csv,noheader,nounits'],text=True).strip().split(',')
        free,temp=map(int,stats)
        if free < 6144 or (temp >= 85 and not allow_warm_gpu):
            print(f'GPU evaluation pending: free={free} MiB, temperature={temp} C',flush=True)
            return
        torch.cuda.set_per_process_memory_fraction(.20,0)
        print(f'Evaluation GPU ready: {free} MiB free, {temp} C, '
              f'warm start allowed={allow_warm_gpu}', flush=True)
        write(OUT/'evaluation_launch.json',dict(code=code_hash(Path(__file__)),
            device=budget.GPU,free_mib=free,temperature_c=temp,allow_warm_gpu=allow_warm_gpu))
        model=intervention.build(args,torch.device('cuda'))
        projection=make_projection(model,'cuda')
        heads=build_heads(model.visual.aggregator,'cuda')
        checkpoint=OUT/'readout.pt'
        if sha(checkpoint)!=read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Frozen fitted checkpoint changed')
        stored=torch.load(checkpoint,map_location='cpu',weights_only=True)
        for arm,head in heads.items():
            head.load_state_dict(stored[arm])
            head.eval()
        readout.OUT=OUT
        readout.ARMS=ARMS
        readout.frozen_forward=lambda m,p,x:frozen(m,p,x,'cuda')
        readout.pair_results=pair_results
        metrics={}
        for ds in retrieval.benchmark_datasets(322):
            metrics[f'{ds.dataset_name}_322']=readout.public_benchmark(
                model,projection,heads,ds,322,args.workers)
        folder=OUT/'pitts30k-val_322'
        full={arm:read(folder/f'{arm}.json')['outcomes'] for arm in ARMS}
        outcomes={arm:[values[i] for i in subset] for arm,values in full.items()}
        hard=dict(queries=len(subset),counts={a:sum(v) for a,v in outcomes.items()},
                  aligned_vs={a:exact_paired(outcomes[a],outcomes['aligned'])
                              for a in ('boq','crop_only','shuffled')})
        write(OUT/'comparison.json',dict(metrics=metrics,pitts_yaw_subset=hard,exploratory=True))
        write(OUT/'progress.json',dict(phase='complete'))
        seal(OUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','evaluate','all'),default='prepare')
    parser.add_argument('--allow-warm-gpu', action='store_true',
                        help='Start a requested evaluation with a warm GPU if it has enough memory.')
    args = parser.parse_args()
    main(args.stage, args.allow_warm_gpu)
