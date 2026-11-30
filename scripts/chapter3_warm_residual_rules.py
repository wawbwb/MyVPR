"""Match Warm structure and training while ablating its residual amplitude rule."""
import argparse
import fcntl
import math
import statistics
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
from scripts.conv_official_diagnosis import author, make_adapter
from scripts.conv_residual_ablation import forward_batch
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import read, write, sha, code_hash, verify, seal, save, restore, parameter_hash
from scripts.train_hcen_vpr import PlaceBatches, tensor_hash
from src.losses.vpr_losses import VPRLossFunction
from src.models.conv_residual_ablation import module_gradient_status
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features
from src.slgd_mid_supervision import gps_filtered_retrieval

OUT=Path('logs/chapter3_warm_residual_rules_v1')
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
        eval=code_hash(EVALUATOR))


def build(args):
    visual=author(args)
    model=make_adapter(visual,ORIGINAL['rho'])
    model.fusion_layers=(12,12,12)
    model.features=MethodType(selected_features,model)
    return model,visual


@torch.inference_mode()
def calibrate(args,data,cache,source):
    out=OUT/'calibration.json'
    identity=dict(warm_seal=source['warm_seal'],study=source['study'],steps=8)
    if out.is_file():
        z=read(out)
        if z['identity']!=identity or not math.isfinite(z['constant']) or z['constant']<=0:
            raise ValueError('Calibration identity differs')
        return z['constant']
    model,_=build(args)
    model.eval()
    schedule=source['config']['schedule'][:8]
    batcher=PlaceBatches(data,cache['train_indices'],schedule)
    acc, count=0.,0
    for images,_,_ in batcher:
        for x in images.cuda().split(4):
            last=model.features(x)[-1]
            patch=last.square().mean(dim=1).sqrt()
            acc+=float(patch.sum(dtype=torch.float64))
            count+=patch.numel()
    constant=acc/count
    if not math.isfinite(constant) or constant<=0:
        raise ValueError('Invalid training-only constant')
    write(out,dict(identity=identity,constant=constant,patches=count))
    return constant


def configure(model,cell,constant):
    arm={'linear':'linear_residual','fixed':'fixed_tanh'}[cell]
    model.neck.arm=model.residual_arm=arm
    model.neck.output_scale*=constant


def train(args,data,cache,source,stage,cell,constant):
    output=OUT/f'{stage}_{cell}'
    schedule=source['config']['schedule']
    if stage=='smoke':
        schedule=schedule[:8]
    open_contract(output,dict(source=source,stage=stage,schedule=schedule,cell=cell,constant=constant),args.resume)
    if (output/'completed.json').is_file():
        verify(output)
        return
    model,visual=build(args)
    frozen=tensor_hash(visual)
    aux_init=tensor_hash(model.neck.aux)
    if parameter_hash(model)!=source['control_initial']:
        raise ValueError('Not original Warm initialization')
    configure(model,cell,constant)
    if parameter_hash(model)!=source['control_initial']:
        raise ValueError('Replacement changed initial parameters')
    active=[p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in active)!=818112:
        raise ValueError('Trainable parameter mismatch')
    images=PlaceBatches(data,cache['train_indices'],schedule)[0][0][:4]
    with torch.inference_mode():
        d=forward_batch(model,images)[0]
        zero=float((d-visual(images.cuda())).abs().max())
    if zero>1e-6:
        raise ValueError('Control must start at the official descriptors')
    optimizer=torch.optim.AdamW(active,lr=ORIGINAL['lr'],weight_decay=0.)
    digest=sha(output/'contract.json')
    state=dict(steps=0,rows=[],contract_sha256=digest,stage_grads={'0':False,'1':False},up_grad=False)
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
    for images,labels,coords in tqdm(loader,total=total,initial=state['steps'],desc=f'Warm {cell} {stage}'):
        optimizer.zero_grad(set_to_none=True)
        d,_,aux,delta,_=forward_batch(model,images,True)
        labels=labels.cuda()
        gps=coords.numpy()
        primary=gps_filtered_retrieval(lossfn,d,labels,gps)
        auxiliary=sum(gps_filtered_retrieval(lossfn,x,labels,gps) for x in aux)/len(aux)
        loss=primary+0.*auxiliary
        if not bool(torch.isfinite(loss) and torch.isfinite(delta).all()):
            raise ValueError('Nonfinite loss or residual')
        loss.backward()
        for k,v in module_gradient_status(model).items():
            state['stage_grads'][k]|=v
        grad=model.neck.up.weight.grad
        state['up_grad']|=grad is not None and bool((grad!=0).any())
        for p in active:
            if p.grad is None:
                p.grad=torch.zeros_like(p)
        torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
        if any(p.grad is not None for p in visual.parameters()):
            raise ValueError('Frozen backbone received gradients')
        optimizer.step()
        state['steps']+=1
        state['rows'].append(dict(loss=float(primary.detach()),relative_residual_mean=float(delta.mean()),
                                  relative_residual_max=float(delta.max())))
        write(output/'progress.json',dict(phase='training',steps=state['steps'],total=total))
        if state['steps']%16==0:
            save(output/'last.pt',model,optimizer,state)
    save(output/'last.pt',model,optimizer,state)
    final=parameter_hash(model)
    restore(output/'last.pt',model,optimizer,digest)
    checks=dict(steps=state['steps']==total, residual_gradients=state['up_grad'] and all(state['stage_grads'].values()),
        official_frozen=tensor_hash(visual)==frozen, auxiliary_frozen=tensor_hash(model.neck.aux)==aux_init,
        updated=final!=source['control_initial'], checkpoint_roundtrip=parameter_hash(model)==final,
        optimizer_clocks=all(int(optimizer.state[p]['step'])==total for p in active))
    if not all(checks.values()):
        raise ValueError(f'Residual training checks failed: {checks}')
    if stage=='train':
        evaluate(SimpleNamespace(root=args.reference,workers=args.workers),model.eval(),output,True)
    write(output/'summary.json',dict(checks=checks,steps=total,zero_start=zero,
        final_parameter_sha256=final,rows=state['rows']))
    write(output/'progress.json',dict(phase='complete',steps=total))
    seal(output)


def report(args):
    verify(OUT/'train_linear')
    verify(OUT/'train_fixed')
    rms=Path('logs/chapter3_warm_spatial_control_v1/spatial_eval')
    verify(rms)
    if read(rms/'contract.json')['source']['warm_seal']!=sha(WARM/'completed.json'):
        raise ValueError('CPU reference has a different Warm checkpoint')
    cells={'linear':OUT/'train_linear','fixed':OUT/'train_fixed','rms':rms}
    training={cell:read(path/'summary.json') for cell,path in cells.items() if cell!='rms'}
    training['rms']=read(WARM/'summary.json')
    summary={cell:dict(last128_mean_relative_residual=statistics.mean(row['relative_residual_mean']
                     for row in values['rows'][-128:])) for cell,values in training.items()}
    tables={}
    for size in (280,322):
        for ds in ('msls-val','pitts30k-val'):
            tag=f'{ds}_{size}'
            variants={cell:read(path/f'{tag}.json') for cell,path in cells.items()}
            ids=[{k:v for k,v in row['evaluation_identity'].items() if k!='parameters_sha256'}
                 for row in variants.values()]
            if any(v!=ids[0] for v in ids):
                raise ValueError('Benchmarks or search backend differ')
            official=read(args.reference/'baseline'/f'{tag}.json')['outcomes']
            tables[tag]=dict(counts={cell:row['correct'] for cell,row in variants.items()},
                recall={cell:row['recall'] for cell,row in variants.items()},
                fixed_vs_linear=exact_paired(variants['linear']['outcomes'],variants['fixed']['outcomes']),
                rms_vs_fixed=exact_paired(variants['fixed']['outcomes'],variants['rms']['outcomes']),
                rms_vs_linear=exact_paired(variants['linear']['outcomes'],variants['rms']['outcomes']),
                vs_historical_official={cell:exact_paired(official,row['outcomes'])
                                        for cell,row in variants.items()})
    p,m=(tables[t] for t in ('pitts30k-val_322','msls-val_322'))
    screens={key:p[key]['net']>0 and m[key]['net']>=0
             for key in ('fixed_vs_linear','rms_vs_fixed','rms_vs_linear')}
    write(OUT/'comparison.json',dict(metrics=tables,training=summary,screens=screens,exploratory=True))
    write(OUT/'progress.json',dict(phase='complete',screens=screens))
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
        constant=calibrate(args,data,cache,source)
        for cell in ('linear','fixed'):
            train(args,data,cache,source,'smoke',cell,constant)
            smoke=verify(OUT/f'smoke_{cell}')
            if smoke['source']!=source or smoke['constant']!=constant:
                raise ValueError('Wrong smoke contract')
        for cell in ('linear','fixed'):
            train(args,data,cache,source,'train',cell,constant)
        report(args)


if __name__=='__main__':
    main()
