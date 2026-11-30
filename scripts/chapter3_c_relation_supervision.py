"""Matched low-amplitude C training with real or shuffled spatial graph supervision."""

import copy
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
from torch.nn import functional as F

from scripts import chapter3_c_spatial_relation as previous
from scripts.train_hcen_vpr import tensor_hash

shared=previous.shared
OUT=Path('logs/chapter3_c_relation_supervision_v1')
ARMS=('boq','retrieval','relations','shuffled')
BATCHES,STEPS=64,256
CAP,AUXILIARY_WEIGHT=.00625,.1
TEACHER_TEMPERATURE,SPATIAL_DENOMINATOR=.2,4.


def heads_for(device):
    initial=previous.heads_for(device)['spatial']
    initial.cap=CAP
    return {arm:copy.deepcopy(initial) for arm in ARMS[1:]}


@torch.no_grad()
def teacher_graph(features):
    nodes=F.adaptive_avg_pool2d(features,4).flatten(2).transpose(1,2)
    centered=nodes-nodes.mean(dim=1,keepdim=True)
    centered=F.normalize(centered,dim=-1)
    appearance=centered@centered.transpose(1,2)/TEACHER_TEMPERATURE
    row,col=torch.meshgrid(torch.arange(4,device=features.device),
                           torch.arange(4,device=features.device),indexing='ij')
    coordinates=torch.stack((row.flatten(),col.flatten()),dim=1).float()
    distance=(coordinates[:,None]-coordinates[None,:]).square().sum(dim=-1)
    logits=appearance-distance/SPATIAL_DENOMINATOR
    logits.masked_fill_(torch.eye(16,device=features.device,dtype=torch.bool),-torch.inf)
    return logits.softmax(dim=-1)


def attention_graph(head,features):
    b,c,h,w=features.shape
    tokens=head.norm(features.flatten(2).transpose(1,2)).transpose(1,2).reshape(b,c,h,w)
    nodes=F.adaptive_avg_pool2d(head.down(tokens),4).flatten(2).transpose(1,2)
    positioned=head.node_norm(nodes)+head.positions[None]
    d=positioned.shape[-1]
    q=F.linear(positioned,head.attention.in_proj_weight[:d],head.attention.in_proj_bias[:d])
    k=F.linear(positioned,head.attention.in_proj_weight[d:2*d],head.attention.in_proj_bias[d:2*d])
    q=q.reshape(b,16,4,d//4).transpose(1,2)
    k=k.reshape(b,16,4,d//4).transpose(1,2)
    return ((q@k.transpose(2,3))/math.sqrt(d//4)).softmax(dim=-1).mean(dim=1)


def shuffled_graph(target,features,head):
    bits=features.detach()[:,:6].mean(dim=(2,3))>0
    identity=(bits.long()*(2**torch.arange(6,device=features.device))).sum(dim=1)
    permutation=head.permutations[identity]
    return target.gather(1,permutation[:,:,None].expand(-1,-1,16)).gather(
        2,permutation[:,None,:].expand(-1,16,-1))


def graph_loss(predicted,target):
    divergence=F.kl_div(predicted.clamp_min(1e-8).log(),target,reduction='none')
    return divergence.sum(dim=-1).mean()


def fit(model,heads,paths):
    final=OUT/'readout.pt'
    if final.exists():
        if shared.sha(final)!=shared.read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Final C checkpoint changed')
        weights=torch.load(final,map_location='cpu',weights_only=True)
        for arm,head in heads.items():
            head.load_state_dict(weights[arm])
        return
    start,trace=0,{arm:[] for arm in heads}
    checkpoint=OUT/'checkpoint.pt'
    optimizers={arm:torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=0.)
                for arm,head in heads.items()}
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['contract']!=shared.sha(OUT/'contract.json'):
            raise ValueError('Training checkpoint contract differs')
        start,trace=saved['step'],saved['trace']
        for arm,head in heads.items():
            head.load_state_dict(saved['models'][arm])
            optimizers[arm].load_state_dict(saved['optimizers'][arm])
    lossfn=shared.VPRLossFunction()
    for step in range(start,STEPS):
        payload=torch.load(paths[step%BATCHES],map_location='cpu',weights_only=True)
        features=payload['features'].cuda()
        target=teacher_graph(features)
        shuffled=shuffled_graph(target,features,heads['shuffled'])
        for arm,head in heads.items():
            optimizer=optimizers[arm]
            optimizer.zero_grad(set_to_none=True)
            descriptor,amplitude=previous.descriptors(model,head,features)
            if step==0:
                torch.testing.assert_close(descriptor,payload['base'].cuda(),rtol=1e-5,atol=1e-6)
                if bool(amplitude.any()):
                    raise ValueError('Zero initialization altered A1+B')
            predicted=attention_graph(head,features)
            auxiliary=graph_loss(predicted,shuffled if arm=='shuffled' else target)
            retrieval=shared.gps_filtered_retrieval(lossfn,descriptor,payload['labels'].cuda(),
                                                    payload['coords'].numpy())
            loss=retrieval if arm=='retrieval' else retrieval+AUXILIARY_WEIGHT*auxiliary
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite graph-supervised loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            trace[arm].append(dict(retrieval=float(retrieval.detach()),graph=float(auxiliary.detach()),
                graph_to_real=float(graph_loss(predicted.detach(),target)),
                amplitude=float(amplitude.detach().mean()),
                capped_fraction=float((amplitude.detach()>=CAP-1e-6).float().mean())))
        if (step+1)%16==0:
            shared.readout.atomic_save(checkpoint,dict(step=step+1,trace=trace,
                contract=shared.sha(OUT/'contract.json'),models={a:h.state_dict() for a,h in heads.items()},
                optimizers={a:o.state_dict() for a,o in optimizers.items()}))
            shared.write(OUT/'progress.json',dict(phase='training',steps=step+1,total=STEPS))
            print('TRAIN',step+1,STEPS,flush=True)
    tmp=final.with_suffix('.pt.tmp')
    torch.save({a:h.state_dict() for a,h in heads.items()},tmp)
    shared.write(OUT/'training_summary.json',dict(steps=STEPS,trace=trace,checkpoint_sha256=shared.sha(tmp)))
    tmp.replace(final)


def comparisons(rows):
    return dict(counts={a:sum(v['outcomes']) for a,v in rows.items()},
        recall={a:v['recall'] for a,v in rows.items()},
        relations_vs={a:shared.exact_paired(rows[a]['outcomes'],rows['relations']['outcomes'])
                      for a in ('boq','retrieval','shuffled')})


@torch.no_grad()
def graph_probe(heads):
    cache=Path('logs/chapter3_c_reliability_v1/gsv_cache')
    files=sorted(cache.glob('*.pt'))[:8]
    if not files:
        return
    measures={arm:[] for arm in heads}
    for path in files:
        if shared.sha(path)!=shared.read(path.with_suffix('.json'))['sha256']:
            raise ValueError('Held-out raw-token cache changed')
        data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        # This earlier GSV cache contains raw normalized L12 tokens at 322px.
        # Its frozen structural graph is a transfer diagnostic, with query places outside C fitting.
        features=data['tokens'][:4].cuda().float().transpose(1,2).reshape(-1,768,23,23)
        target=teacher_graph(features)
        for arm,head in heads.items():
            predicted=attention_graph(head,features)
            measures[arm].append(float(graph_loss(predicted,target)))
    shared.write(OUT/'heldout_graph_probe.json',dict(images=len(files)*4,
        scope='Raw normalized L12 GSV tokens from places outside C training; graph diagnostic',
        kl_to_real={a:float(np.mean(values)) for a,values in measures.items()}))


def evaluate(model,heads,args):
    reader=shared.readout
    reader.OUT,reader.ARMS=OUT,ARMS
    reader.describe,reader.pair_results=previous.describe,comparisons
    for head in heads.values():
        head.eval()
    graph_probe(heads)
    results={f'{ds.dataset_name}_322':reader.public_benchmark(model,None,heads,ds,322,args.workers)
             for ds in shared.retrieval.benchmark_datasets(322)}
    subset=shared.audit_query_subset()
    rows={a:shared.read(OUT/'pitts30k-val_322'/f'{a}.json')['outcomes'] for a in ARMS}
    rows={a:[v[i] for i in subset] for a,v in rows.items()}
    subgroup=dict(queries=len(subset),counts={a:sum(v) for a,v in rows.items()},
        relations_vs={a:shared.exact_paired(rows[a],rows['relations']) for a in ('boq','retrieval','shuffled')})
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
        if free<8192 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected established GPU with 8 GiB free; free={free} MiB')
        torch.cuda.set_per_process_memory_fraction(.3,0)
        shared.verify(previous.OUT)
        paths=[]
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),
            model_code=shared.code_hash(ROOT/'src/models/chapter3_spatial_relation.py'),
            cache_source=shared.sha(previous.OUT/'completed.json'),arms=list(ARMS),
            cap=CAP,steps=STEPS,batches=BATCHES,weight=AUXILIARY_WEIGHT,
            teacher_temperature=TEACHER_TEMPERATURE,spatial_denominator=SPATIAL_DENOMINATOR,
            teacher='Frozen centered regional affinity plus squared grid-distance prior; diagonal excluded',
            shuffled='Joint row-column permutation preserving graph entries and diagonal',
            seed=shared.readout.SEED),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        for i in range(BATCHES):
            folder=previous.OUT/'training_cache'
            path=folder/f'{i:04d}.pt'
            if shared.sha(path)!=shared.read(folder/f'{i:04d}.json')['sha256']:
                raise ValueError('Original A1+B feature cache changed')
            paths.append(path)
        args=shared.rules.settings(True)
        model=shared.intervention.build(args,torch.device('cuda'))
        frozen_hash=tensor_hash(model)
        heads=heads_for('cuda')
        print('GPU ready',free,'MiB; graph-supervised arms',ARMS,'cap',CAP,flush=True)
        fit(model,heads,paths)
        if tensor_hash(model)!=frozen_hash or any(p.grad is not None for p in model.parameters()):
            raise ValueError('Frozen A1+B parameters changed')
        evaluate(model,heads,args)
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
