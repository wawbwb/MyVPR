"""Test whether the Warm anchor's spatial operators outperform a pointwise control."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType, SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.chapter3_resume_cpu_eval import evaluate, SOURCE as EVALUATOR
from scripts.conv_official_layers import base_contract, POLICY as ORIGINAL
from scripts.conv_official_diagnosis import author, make_adapter, load_parameters
from scripts.conv_residual_ablation import forward_batch
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import read, write, sha, code_hash, verify, seal, save, restore, parameter_hash
from scripts.train_hcen_vpr import PlaceBatches, tensor_hash
from src.conditional_complement_protocol import WARM_PARAMETER_SHA
from src.losses.vpr_losses import VPRLossFunction
from src.models.chapter3_warm_pointwise import PointwiseNine, strip_spatial
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features
from src.slgd_mid_supervision import gps_filtered_retrieval

OUT=Path('logs/chapter3_warm_spatial_control_v1')
WARM=Path('logs/conv_official_layers_v1/last_only')
GPU='00000000:02:00.0'


def settings(resume):
    return SimpleNamespace(resume=resume, workers=4, reference=Path('logs/conv_official_boq_v1'),
        diagnosis=Path('logs/conv_official_diagnosis_v1'), official_cache=Path('.cache/boq_official_v1'),
        dino_source=Path('/home/wt/.cache/torch/hub/facebookresearch_dinov2_main'),
        dataset_root=Path('datasets/gsv_cities'), source=Path('logs/slgd_hard_v2_audit'),
        teacher=Path('logs/slgd_v1/teacher_pilot'), cache=Path('.cache/slgd_mid_v1_pilot'))


def context(args):
    base,data,cache=base_contract(args,'official_selected_layer_training')
    warm=verify(WARM)
    if any(warm.get(k)!=v for k,v in base.items()) or warm['fusion_layers']!=[12,12,12] or warm['arm']!='last_only':
        raise ValueError('Warm training provenance does not match')
    control=read(WARM/'initial.json')
    return data,cache,dict(warm_seal=sha(WARM/'completed.json'),config=base,
        control_initial=control['initial_parameter_sha256'],study=code_hash(Path(__file__)),
        operator=code_hash(ROOT/'src/models/chapter3_warm_pointwise.py'),eval=code_hash(EVALUATOR))


def build(args):
    visual=author(args)
    model=make_adapter(visual,ORIGINAL['rho'])
    model.fusion_layers=(12,12,12)
    model.features=MethodType(selected_features,model)
    return model,visual


def pointwise(args,data,cache,source,stage):
    output=OUT/stage
    schedule=source['config']['schedule']
    if stage=='smoke':
        schedule=schedule[:8]
    open_contract(output,dict(source=source,stage=stage,schedule=schedule),args.resume)
    if (output/'completed.json').is_file():
        verify(output)
        return
    model,visual=build(args)
    frozen=tensor_hash(visual)
    aux_init=tensor_hash(model.neck.aux)
    if parameter_hash(model)!=source['control_initial']:
        raise ValueError('Not original Warm initialization')
    strip_spatial(model.neck)
    if parameter_hash(model)!=source['control_initial']:
        raise ValueError('Replacement changed initial parameters')
    active=[p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in active)!=818112:
        raise ValueError('Trainable parameter mismatch')
    replacements=[m for m in model.neck.modules() if isinstance(m,PointwiseNine)]
    images=PlaceBatches(data,cache['train_indices'],schedule)[0][0][:4]
    with torch.inference_mode():
        d=forward_batch(model,images)[0]
        zero=float((d-visual(images.cuda())).abs().max())
    if zero>1e-6:
        raise ValueError('Pointwise control must start at the official descriptors')
    optimizer=torch.optim.AdamW(active,lr=ORIGINAL['lr'],weight_decay=0.)
    digest=sha(output/'contract.json')
    state=dict(steps=0,rows=[],contract_sha256=digest,weights_seen=[[False]*9 for _ in replacements])
    if (output/'last.pt').is_file():
        state=restore(output/'last.pt',model,optimizer,digest)
    else:
        save(output/'last.pt',model,optimizer,state)
    total=len(schedule)
    if not 0<=state['steps']<=total or len(state['rows'])!=state['steps']:
        raise ValueError('Checkpoint progress mismatch')
    model.train()
    lossfn=VPRLossFunction()
    loader=DataLoader(PlaceBatches(data,cache['train_indices'],schedule[state['steps']:]),
                      batch_size=None,num_workers=args.workers)
    for images,labels,coords in tqdm(loader,total=total,initial=state['steps'],desc=f'Warm pointwise {stage}'):
        optimizer.zero_grad(set_to_none=True)
        d,_,aux,delta,_=forward_batch(model,images,True)
        labels=labels.cuda()
        gps=coords.numpy()
        primary=gps_filtered_retrieval(lossfn,d,labels,gps)
        auxiliary=sum(gps_filtered_retrieval(lossfn,x,labels,gps) for x in aux)/len(aux)
        loss=primary+0.*auxiliary
        if not bool(torch.isfinite(loss)) or float(delta.max())>ORIGINAL['rho']+1e-6:
            raise ValueError('Nonfinite loss or cap violation')
        loss.backward()
        for i,m in enumerate(replacements):
            if m.weight.grad is None:
                raise ValueError('A replacement has no gradient tensor')
            seen=(m.weight.grad.reshape(-1,9)!=0).any(0).tolist()
            state['weights_seen'][i]=[a or b for a,b in zip(state['weights_seen'][i],seen)]
        for p in active:
            if p.grad is None:
                p.grad=torch.zeros_like(p)
        torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
        if any(p.grad is not None for p in visual.parameters()):
            raise ValueError('Frozen backbone received gradients')
        optimizer.step()
        state['steps']+=1
        state['rows'].append(dict(loss=float(primary.detach()),relative_residual_mean=float(delta.mean())))
        write(output/'progress.json',dict(phase='training',steps=state['steps'],total=total))
        if state['steps']%16==0:
            save(output/'last.pt',model,optimizer,state)
    save(output/'last.pt',model,optimizer,state)
    final=parameter_hash(model)
    restore(output/'last.pt',model,optimizer,digest)
    checks=dict(steps=state['steps']==total, all_taps_active=all(map(all,state['weights_seen'])),
        official_frozen=tensor_hash(visual)==frozen, auxiliary_frozen=tensor_hash(model.neck.aux)==aux_init,
        updated=final!=source['control_initial'], checkpoint_roundtrip=parameter_hash(model)==final,
        optimizer_clocks=all(int(optimizer.state[p]['step'])==total for p in active))
    if not all(checks.values()):
        raise ValueError(f'Pointwise training checks failed: {checks}')
    if stage=='train':
        evaluate(SimpleNamespace(root=args.reference,workers=args.workers),model.eval(),output,True)
    write(output/'summary.json',dict(checks=checks,steps=total,zero_start=zero,
        final_parameter_sha256=final,weights_seen=state['weights_seen'],rows=state['rows']))
    write(output/'progress.json',dict(phase='complete',steps=total))
    seal(output)


def spatial(args,source):
    output=OUT/'spatial_eval'
    open_contract(output,dict(source=source,stage='frozen_warm_cpu_replay'),args.resume)
    if (output/'completed.json').is_file():
        verify(output)
        return
    model,_=build(args)
    state=load_parameters(model,WARM/'last.pt')
    if (state['steps']!=2048 or parameter_hash(model)!=WARM_PARAMETER_SHA
            or state['contract_sha256']!=sha(WARM/'contract.json')):
        raise ValueError('Unexpected Warm checkpoint')
    evaluate(SimpleNamespace(root=args.reference,workers=args.workers),model.eval(),output,True)
    write(output/'progress.json',dict(phase='complete'))
    seal(output)


def report():
    verify(OUT/'train')
    verify(OUT/'spatial_eval')
    tables={}
    for size in (280,322):
        for ds in ('msls-val','pitts30k-val'):
            tag=f'{ds}_{size}'
            p=read(OUT/'train'/f'{tag}.json')
            s=read(OUT/'spatial_eval'/f'{tag}.json')
            old=read(WARM/f'{tag}.json')
            identities=[{k:v for k,v in entry['evaluation_identity'].items() if k!='parameters_sha256'}
                        for entry in (p,s)]
            if identities[0]!=identities[1]:
                raise ValueError('Benchmarks or search backend differ')
            tables[tag]=dict(counts=dict(pointwise=p['correct'],spatial=s['correct'],spatial_historical=old['correct']),
                recall=dict(pointwise=p['recall'],spatial=s['recall']),
                spatial_vs_pointwise=exact_paired(p['outcomes'],s['outcomes']),
                cpu_vs_gpu_warm=exact_paired(old['outcomes'],s['outcomes']))
    p,m=(tables[t]['spatial_vs_pointwise']['net'] for t in ('pitts30k-val_322','msls-val_322'))
    write(OUT/'comparison.json',dict(metrics=tables,screen=p>0 and m>=0,exploratory=True))
    write(OUT/'progress.json',dict(phase='complete',screen=p>0 and m>=0))
    seal(OUT)


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,action='store_true')
    parser.add_argument('--resume',action='store_true')
    opts=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
        raise ValueError('Expose only GPU1')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ids=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=index,power.limit',
            '--format=csv,noheader,nounits'],text=True).strip().split(',')
        if len(ids)!=2 or int(ids[0])!=1 or float(ids[1])!=250:
            raise ValueError('GPU1 must be limited to 250 W')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('CUDA GPU1 unavailable')
        torch.cuda.set_per_process_memory_fraction(.65,0)
        OUT.mkdir(exist_ok=True)
        args=settings(opts.resume)
        data,cache,source=context(args)
        pointwise(args,data,cache,source,'smoke')
        if verify(OUT/'smoke')['source']!=source:
            raise ValueError('Wrong smoke contract')
        pointwise(args,data,cache,source,'train')
        spatial(args,source)
        report()


if __name__=='__main__':
    main()
