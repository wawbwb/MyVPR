"""Independent cross-depth readout factorial using frozen BoQ and matched MS loss."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts import chapter3_hard_rank as ref
from scripts.chapter3_resume_cpu_eval import evaluate, SOURCE as EVALUATOR
from scripts.train_slgd import read, write, sha, code_hash, verify, seal, save, restore, parameter_hash
from src.models.chapter3_independent_readout import attach
from src.hcen_plain_protocol import canonical_features
from src.losses.vpr_losses import VPRLossFunction
from src.official_adaptation import exact_paired
from src.slgd_mid_supervision import gps_filtered_retrieval

PARENT = Path('logs/chapter3_hard_rank_recovery_v2')
OUT = Path('logs/chapter3_independent_readout_v1')
ARMS = ('last_ms', 'cross_ms')
POLICY = dict(operator='normalize(warm + independent - vanilla)',
              rho_per_path=.025, loss='original GPS-filtered MultiSimilarity',
              screen='Pitts322 positive and MSLS322 nonnegative per contrast')
GPU = '00000000:02:00.0'


def source_identity():
    a = PARENT/'train_aggregate'
    source = verify(a)
    for arm in ARMS:
        d = PARENT/f'train_{arm}'
        verify(d)
        if sha(d/'completed.json') != source['completed'][arm]:
            raise ValueError('Sealed controls differ from aggregate provenance')
    return dict(policy=POLICY, code=code_hash(Path(__file__)),
                model_code=code_hash(ROOT/'src/models/chapter3_independent_readout.py'), eval_code=code_hash(EVALUATOR),
                gallery=sha(PARENT/'gallery'/'completed.json'),
                controls={a: source['completed'][a] for a in ARMS})


def report(source):
    tables={}
    for size in (280,322):
        for dataset in ('msls-val','pitts30k-val'):
            tag=f'{dataset}_{size}.json'
            files={
                'last_shared':PARENT/'train_last_ms',
                'cross_shared':PARENT/'train_cross_ms',
                'last_independent':OUT/'train_last_ms',
                'cross_independent':OUT/'train_cross_ms',
            }
            rows={a:read(d/tag) for a,d in files.items()}
            views=[{k:v for k,v in value['evaluation_identity'].items() if k!='parameters_sha256'} for value in rows.values()]
            if any(v!=views[0] for v in views):
                raise ValueError('Evaluation backend or benchmark identity differs')
            pairs={}
            for name, left, right in (
                ('depth_when_independent','last_independent','cross_independent'),
                ('depth_when_shared','last_shared','cross_shared'),
                ('independent_with_cross','cross_shared','cross_independent'),
                ('independent_with_last','last_shared','last_independent'),
            ):
                pairs[name]=exact_paired(rows[left]['outcomes'],rows[right]['outcomes'])
            tables[tag[:-5]]=dict(counts={a:x['correct'] for a,x in rows.items()},
                recall={a:x['recall'] for a,x in rows.items()},contrasts=pairs)
    p,m = (tables[k]['contrasts'] for k in ('pitts30k-val_322','msls-val_322'))
    screens={k:p[k]['net']>0 and m[k]['net']>=0
             for k in ('depth_when_independent','independent_with_cross')}
    result=dict(protocol=source,comparisons=tables,screens=screens,exploratory_only=True)
    write(OUT/'comparison.json',result)
    return result


def train(action, arm, resume, source):
    output = OUT/f'{action}_{arm}'
    args = SimpleNamespace(root=PARENT, stage=action, command='train', arm=arm, workers=4,
        warm_start=Path('logs/conv_official_layers_v1/last_only'),reference=Path('logs/conv_official_boq_v1'),
        diagnosis=Path('logs/conv_official_diagnosis_v1'),official_cache=Path('.cache/boq_official_v1'),
        dino_source=Path('/home/wt/.cache/torch/hub/facebookresearch_dinov2_main'),
        dataset_root=Path('datasets/gsv_cities'),source=Path('logs/slgd_hard_v2_audit'),
        teacher=Path('logs/slgd_v1/teacher_pilot'),cache=Path('.cache/slgd_mid_v1_pilot'))
    c,data,cache=ref.study_contract(args)
    control=PARENT/f'{action}_{arm}'
    if c!=verify(control):
        raise ValueError('Parent training/smoke contract does not match')
    if action=='train':
        for cell in ARMS:
            smoke=OUT/f'smoke_{cell}'
            if verify(smoke)['source']!=source or not all(read(smoke/'summary.json')['checks'].values()):
                raise ValueError('Both current smoke cells must pass')
    contract=dict(parent=c,source=source,stage=action)
    ref.open_contract(output,contract,resume)
    if (output/'completed.json').exists():
        verify(output)
        return
    batches=ref.PlaceBatches(data,cache['train_indices'],c['schedule'])
    model,active,initial=ref.make_model(args,batches[0][0])
    if initial!=read(control/'initial.json'):
        raise ValueError('Initial parameters differ from matched control')
    with torch.inference_mode():
        features=canonical_features(model.features(batches[0][0][:4].cuda()))
        baseline=model.aggregate(*features)[0]
        attach(model)
        difference=float((model.aggregate(*features)[0]-baseline).abs().max())
    if difference>1e-6:
        raise ValueError('Independent readout failed to reproduce Warm at initialization')
    optimizer=torch.optim.AdamW(list(active.values()),lr=ref.POLICY['complement_lr'],
                                weight_decay=ref.POLICY['weight_decay'])
    identity=sha(output/'contract.json')
    if (output/'last.pt').exists():
        if read(output/'initial.json')!=initial:
            raise ValueError('Initial record differs')
        state=restore(output/'last.pt',model,optimizer,identity)
    else:
        write(output/'initial.json',initial)
        state=dict(steps=0,rows=[],contract_sha256=identity,gradients={k:False for k in ref.conditional_gradient_status(model.neck)})
        save(output/'last.pt',model,optimizer,state)
    total=len(c['schedule'])
    start=state['steps']
    if not 0<=start<=total or len(state['rows'])!=start:
        raise ValueError('Checkpoint step inventory differs')
    a,aux=(ref.anchor_hash(model),ref.tensor_hash(model.neck.aux))
    train_rows=ref.PlaceBatches(data,cache['train_indices'],c['schedule'][start:])
    loader=DataLoader(train_rows,batch_size=None,num_workers=args.workers)
    model.train()
    lossfn=VPRLossFunction()
    for images,labels,coords in tqdm(loader,total=total,initial=start,desc=f'Independent {arm} {action}'):
        optimizer.zero_grad(set_to_none=True)
        z,delta,stats=ref.training_forward(model,images)
        loss=ref.gps_filtered_retrieval(lossfn,z,labels.cuda(),coords.numpy())
        if not bool(torch.isfinite(loss)) or float(delta.max())>ref.POLICY['rho']+1e-6:
            raise ValueError('Nonfinite loss or cap violation')
        loss.backward()
        for k,v in ref.conditional_gradient_status(model.neck).items():
            state['gradients'][k]|=v
        if any(p.grad is None for p in active.values()):
            raise ValueError('Unused complement parameter')
        torch.nn.utils.clip_grad_norm_(list(active.values()),ref.POLICY['clip'],error_if_nonfinite=True)
        optimizer.step()
        state['steps']+=1
        state['rows'].append(dict(step=state['steps'], loss=float(loss.detach()), conditional=stats,
                                  relative_residual_max=float(delta.max())))
        write(output/'progress.json',dict(phase='training',steps=state['steps'],total=total))
        if state['steps']%16==0:
            save(output/'last.pt',model,optimizer,state)
    save(output/'last.pt',model,optimizer,state)
    final=parameter_hash(model)
    restore(output/'last.pt',model,optimizer,identity)
    rows=state['rows']
    checks=dict(complete=len(rows)==state['steps']==total,anchor=ref.anchor_hash(model)==a,
        auxiliary=ref.tensor_hash(model.neck.aux)==aux,
        backbone=ref.tensor_hash(model.visual)==initial['frozen_tensor_sha256'],
        zero_start=difference<=1e-6,
        gradients=all(state['gradients'].values()),updated=final!=initial['initial_parameter_sha256'],
        roundtrip=parameter_hash(model)==final,
        optimizer=all(int(optimizer.state[p]['step'])==total for p in active.values()))
    if not all(checks.values()):
        raise ValueError(f'Protection checks failed: {checks}')
    optimizer.zero_grad(set_to_none=True)
    if action=='train':
        evaluate(SimpleNamespace(root=args.reference,workers=args.workers),model.eval(),output,True)
    write(output/'summary.json',dict(checks=checks,final_parameter_sha256=final,rows=rows))
    write(output/'progress.json',dict(phase='complete',steps=total))
    seal(output)


def main():
    import subprocess

    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,action='store_true')
    p.add_argument('--resume',action='store_true')
    opts=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
        raise ValueError('Expose physical GPU1 only')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ids=subprocess.check_output(['nvidia-smi','-i',GPU,
            '--query-gpu=index,power.limit','--format=csv,noheader,nounits'],text=True).strip().split(',')
        if len(ids)!=2 or int(ids[0])!=1 or float(ids[1])!=250:
            raise ValueError('GPU1 power limit must be 250 W')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('GPU1 CUDA unavailable')
        torch.cuda.set_per_process_memory_fraction(.65,0)
        v=torch.ones((64,64),device='cuda')
        if (v@v).sum().item()!=64**3:
            raise ValueError('CUDA probe failed')
        source=source_identity()
        OUT.mkdir(exist_ok=True)
        for stage in ('smoke','train'):
            for arm in ARMS:
                train(stage,arm,opts.resume,source)
        for arm in ARMS:
            verify(OUT/f'train_{arm}')
        result=report(source)
        write(OUT/'progress.json',dict(phase='complete',screens=result['screens']))
        seal(OUT)


if __name__=='__main__':
    main()
