"""Single treatment: protect Warm-correct margins during hard-rank training."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts import chapter3_hard_rank as ref
from scripts.chapter3_resume_cpu_eval import evaluate, SOURCE as EVALUATOR
from scripts.train_slgd import read, write, sha, code_hash, verify, seal, save, restore, parameter_hash
from src.chapter3_hard_rank import ranking_loss, RANK_WEIGHT
from src.losses.vpr_losses import VPRLossFunction
from src.official_adaptation import exact_paired
from src.slgd_mid_supervision import gps_filtered_retrieval

PARENT = Path('logs/chapter3_hard_rank_recovery_v2')
OUT = Path('logs/chapter3_hard_rank_protection_v1')
ARMS = ('cross_ms', 'cross_rank')
POLICY = dict(max_warm_margin=.05, allowed_margin_drop=.001, weight=1.0)
GPU = '00000000:02:00.0'


def protect(margin, warm):
    eligible = (warm > 0) & (warm <= POLICY['max_warm_margin'])
    drop = (warm - POLICY['allowed_margin_drop'] - margin).relu()
    return (drop * eligible).sum()/eligible.sum().clamp_min(1), eligible, eligible & (drop > 0)


def source_identity():
    a = PARENT/'train_aggregate'
    source = verify(a)
    for arm in ARMS:
        d = PARENT/f'train_{arm}'
        verify(d)
        if sha(d/'completed.json') != source['completed'][arm]:
            raise ValueError('Sealed controls differ from aggregate provenance')
    return dict(policy=POLICY, code=code_hash(Path(__file__)), eval_code=code_hash(EVALUATOR),
                gallery=sha(PARENT/'gallery'/'completed.json'),
                controls={a: source['completed'][a] for a in ARMS})


def compare_outcomes(ms, rank, protected):
    rank_pair = exact_paired(ms, rank)
    guard_pair = exact_paired(ms, protected)
    return dict(vs_ms=guard_pair, vs_rank=exact_paired(rank, protected),
                rank_vs_ms=rank_pair,
                retained_rank_corrections=sorted(set(rank_pair['corrections']) & set(guard_pair['corrections'])),
                recovered_rank_regressions=sorted(set(rank_pair['regressions'])-set(guard_pair['regressions'])))


def report(source, output):
    tables = {}
    for size in (280,322):
        for dataset in ('msls-val','pitts30k-val'):
            tag = f'{dataset}_{size}.json'
            originals = [read(PARENT/f'train_{a}'/tag) for a in ARMS]
            current = read(output/tag)
            ident = {k:v for k,v in current['evaluation_identity'].items() if k!='parameters_sha256'}
            for x in originals:
                if {k:v for k,v in x['evaluation_identity'].items() if k!='parameters_sha256'} != ident:
                    raise ValueError('Evaluation backend or benchmark identity differs')
            tables[tag[:-5]] = compare_outcomes(*(x['outcomes'] for x in originals),current['outcomes'])
    p,m = (tables[k] for k in ('pitts30k-val_322','msls-val_322'))
    all_retained = all(len(t['retained_rank_corrections'])==len(t['rank_vs_ms']['corrections']) for t in (p,m))
    fewer_regressions = sum(len(t['vs_ms']['regressions']) for t in (p,m)) < sum(
        len(t['rank_vs_ms']['regressions']) for t in (p,m))
    result = dict(protocol=source, comparisons=tables, all_primary_rank_corrections_retained=all_retained,
        fewer_primary_regressions=fewer_regressions,
        protection_screen=all_retained and fewer_regressions and p['vs_rank']['net']>0 and m['vs_rank']['net']>=0,
        main_baseline_screen=p['vs_ms']['net']>0 and m['vs_ms']['net']>=0)
    write(OUT/'comparison.json',result)
    return result


def train(action, resume, source):
    output = OUT/action
    args = SimpleNamespace(root=PARENT, stage=action, command='train', arm='cross_rank', workers=4,
        warm_start=Path('logs/conv_official_layers_v1/last_only'),reference=Path('logs/conv_official_boq_v1'),
        diagnosis=Path('logs/conv_official_diagnosis_v1'),official_cache=Path('.cache/boq_official_v1'),
        dino_source=Path('/home/wt/.cache/torch/hub/facebookresearch_dinov2_main'),
        dataset_root=Path('datasets/gsv_cities'),source=Path('logs/slgd_hard_v2_audit'),
        teacher=Path('logs/slgd_v1/teacher_pilot'),cache=Path('.cache/slgd_mid_v1_pilot'))
    c,data,cache=ref.study_contract(args)
    control=PARENT/('train_cross_rank' if action=='train' else 'smoke_cross_rank')
    if c!=verify(control):
        raise ValueError('Parent training/smoke contract does not match')
    if action=='train':
        smoke=OUT/'smoke'
        if verify(smoke)['source']!=source or not all(read(smoke/'summary.json')['checks'].values()):
            raise ValueError('Current protection smoke required')
    contract=dict(parent=c,source=source,stage=action)
    ref.open_contract(output,contract,resume)
    if (output/'completed.json').exists():
        verify(output)
        return
    batches=ref.PlaceBatches(data,cache['train_indices'],c['schedule'])
    model,active,initial=ref.make_model(args,batches[0][0])
    if initial!=read(control/'initial.json'):
        raise ValueError('Initial parameters differ from matched control')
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
    gallery=np.load(PARENT/'gallery'/'bank.npy',mmap_mode='r')
    with np.load(PARENT/'gallery'/'targets.npz') as archive:
        targets=dict(archive)
    a,aux=(ref.anchor_hash(model),ref.tensor_hash(model.neck.aux))
    train_rows=ref.PlaceBatches(data,cache['train_indices'],c['schedule'][start:])
    loader=DataLoader(train_rows,batch_size=None,num_workers=args.workers)
    model.train()
    lossfn=VPRLossFunction()
    for images,labels,coords in tqdm(loader,total=total,initial=start,desc=f'Protection {action}'):
        optimizer.zero_grad(set_to_none=True)
        z,delta,stats=ref.training_forward(model,images)
        ms=ref.gps_filtered_retrieval(lossfn,z,labels.cuda(),coords.numpy())
        q=(4*labels.reshape(-1,4)[:,:1]+torch.arange(4)).flatten().numpy()
        if not np.array_equal(coords.numpy(),targets['coordinates'][q]):
            raise ValueError('Training batch differs from sealed views')
        p,n=(torch.as_tensor(gallery[targets[key][q]],device=z.device) for key in ('positive','negative'))
        warm=torch.as_tensor(targets['warm_margin'][q],device=z.device)
        error=warm<=0
        rank,margin=ranking_loss(z,p,n,error)
        guard,eligible,violated=protect(margin,warm)
        loss=ms+RANK_WEIGHT*rank+POLICY['weight']*guard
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
        state['rows'].append(dict(step=state['steps'],ms=float(ms.detach()),rank=float(rank.detach()),
            protection=float(guard.detach()),rank_error_rows=int(error.sum()),eligible=int(eligible.sum()),
            violated=int(violated.sum()),conditional=stats,
            error_margin=float(margin[error].detach().mean()) if bool(error.any()) else None,
            protected_margin_drop=float((warm-margin)[eligible].detach().mean()) if bool(eligible.any()) else None))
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
        rank_seen=any(x['rank_error_rows'] for x in rows),eligible_seen=any(x['eligible'] for x in rows),
        protection_seen=action=='smoke' or any(x['violated'] for x in rows),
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
            train(stage,opts.resume,source)
        verify(OUT/'train')
        result=report(source,OUT/'train')
        write(OUT/'progress.json',dict(phase='complete',protection_screen=result['protection_screen'],
                                      main_baseline_screen=result['main_baseline_screen']))
        seal(OUT)


if __name__=='__main__':
    main()
