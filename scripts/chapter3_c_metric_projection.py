"""Frozen A1+B descriptors with train-only compressed metric projection controls."""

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
from torch import nn
from torch.nn import functional as F

from scripts import chapter3_overlap_readout as shared
from src.chapter3_hard_rank import mine,ranking_loss
from src.models.relation_metric import canonical_columns
from src.slgd_hard_protocol import distance_metres

OUT=Path('logs/chapter3_c_metric_projection_v1')
CACHE=shared.context.CACHE_SOURCE
PUBLIC=Path('logs/chapter3_c_spatial_relation_v1')
GSV=Path('logs/chapter3_c_reliability_v1')
ARMS=('boq','centered','pca','whitened','metric_ms','metric_rank')
DIM,BATCHES,STEPS,REFRESH=1024,256,512,16


class MetricProjection(nn.Module):
    def __init__(self,mean,basis):
        super().__init__()
        self.register_buffer('mean',mean.clone())
        self.linear=nn.Linear(len(mean),basis.shape[1],bias=False).to(mean.device)
        with torch.no_grad():
            self.linear.weight.copy_(basis.T)

    def forward(self,x):
        return F.normalize(self.linear(x-self.mean),dim=-1)


def training_bank(schedule):
    path=OUT/'training_bank.pt'
    if path.exists():
        if shared.sha(path)!=shared.read(OUT/'training_bank.json')['sha256']:
            raise ValueError('Unique training descriptor bank changed')
        return torch.load(path,map_location='cpu',weights_only=True)
    places={}
    for i,batch in enumerate(schedule):
        source=CACHE/'training_cache'/f'{i:04d}.pt'
        if not source.exists():
            raise ValueError('Missing frozen A1+B training cache')
        row=torch.load(source,map_location='cpu',weights_only=True,mmap=True)
        if row['labels'].tolist()!=np.repeat(batch,4).tolist():
            raise ValueError('Descriptor cache batch labels changed')
        for offset,label in enumerate(batch):
            sl=slice(4*offset,4*(offset+1))
            if label in places:
                old,coords=places[label]
                torch.testing.assert_close(row['base'][sl],old,rtol=1e-5,atol=1e-6)
                torch.testing.assert_close(row['coords'][sl],coords,rtol=0,atol=0)
            else:
                places[label]=(row['base'][sl].clone(),row['coords'][sl].clone())
        if (i+1)%32==0:
            print('BANK',i+1,len(schedule),flush=True)
    identities={label:i for i,label in enumerate(places)}
    values=torch.cat([x[0] for x in places.values()])
    coords=torch.cat([x[1] for x in places.values()])
    shared.retrieval.validate_array(values.numpy(),len(values))
    batches=[torch.tensor([4*identities[label]+view for label in batch for view in range(4)])
             for batch in schedule]
    result=dict(values=values,coords=coords,batches=batches,
                labels=torch.arange(len(places)).repeat_interleave(4))
    shared.readout.atomic_save(path,result)
    shared.write(OUT/'training_bank.json',dict(sha256=shared.sha(path),places=len(places),images=len(values)))
    return result


def fit_basis(values):
    path=OUT/'basis.pt'
    if path.exists():
        if shared.sha(path)!=shared.read(OUT/'basis.json')['sha256']:
            raise ValueError('Fitted PCA basis changed')
        return torch.load(path,map_location='cpu',weights_only=True)
    mean=values.mean(dim=0)
    torch.manual_seed(shared.readout.SEED)
    with torch.no_grad():
        _,singular,basis=torch.pca_lowrank(values-mean,q=DIM+32,center=False,niter=2)
        basis=canonical_columns(basis[:,:DIM])
        variance=singular[:DIM].square()/(len(values)-1)
        floor=1e-3*variance.mean()
        whiten=basis/(variance+floor).sqrt()[None]
    result=dict(mean=mean.cpu(),basis=basis.cpu(),whiten=whiten.cpu(),variance=variance.cpu())
    shared.readout.atomic_save(path,result)
    shared.write(OUT/'basis.json',dict(sha256=shared.sha(path),dimension=DIM,
        captured_centered_energy=float(singular[:DIM].square().sum()/(values-mean).square().sum())))
    print('PCA',shared.read(OUT/'basis.json'),flush=True)
    return result


def fit_heads(values,data,basis):
    mean,b= basis['mean'].cuda(),basis['basis'].cuda()
    initial=MetricProjection(mean,b)
    heads={name:copy.deepcopy(initial) for name in ('metric_ms','metric_rank')}
    final=OUT/'heads.pt'
    if final.exists():
        if shared.sha(final)!=shared.read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Learned metric weights changed')
        stored=torch.load(final,map_location='cpu',weights_only=True)
        for a,h in heads.items():
            h.load_state_dict(stored[a])
        return heads
    optimizers={a:torch.optim.AdamW(h.parameters(),lr=1e-5,weight_decay=0.) for a,h in heads.items()}
    start,trace=0,{a:[] for a in heads}
    checkpoint=OUT/'checkpoint.pt'
    if checkpoint.exists():
        old=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if old['contract']!=shared.sha(OUT/'contract.json'):
            raise ValueError('Projection training checkpoint differs')
        start,trace=old['step'],old['trace']
        for a,h in heads.items():
            h.load_state_dict(old['models'][a])
            optimizers[a].load_state_dict(old['optimizers'][a])
    lossfn=shared.VPRLossFunction()
    labels=data['labels'].cuda()
    coordinates=data['coords'].numpy()
    banks={}
    for step in range(start,STEPS):
        if step%REFRESH==0 or not banks:
            with torch.no_grad():
                banks={a:torch.cat([h(part) for part in values.split(256)]).detach() for a,h in heads.items()}
        indices=data['batches'][step%BATCHES].cuda()
        for name,head in heads.items():
            optimizer=optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            descriptor=head(values[indices])
            with torch.no_grad():
                positive,negative,_=mine(banks[name],coordinates,indices.cpu().numpy())
            ms=shared.gps_filtered_retrieval(lossfn,descriptor,labels[indices],coordinates[indices.cpu().numpy()])
            rank,margin=ranking_loss(descriptor,banks[name][positive],banks[name][negative],
                                     torch.ones(len(indices),dtype=torch.bool,device='cuda'))
            loss=ms+rank if name=='metric_rank' else ms
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite compressed-metric loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            trace[name].append(dict(ms=float(ms.detach()),rank=float(rank.detach()),
                mean_margin=float(margin.detach().mean()),misranked=int((margin.detach()<=0).sum())))
        if (step+1)%16==0:
            shared.readout.atomic_save(checkpoint,dict(step=step+1,trace=trace,
                contract=shared.sha(OUT/'contract.json'),models={a:h.state_dict() for a,h in heads.items()},
                optimizers={a:o.state_dict() for a,o in optimizers.items()}))
            shared.write(OUT/'progress.json',dict(phase='metric_training',steps=step+1,total=STEPS))
            print('TRAIN',step+1,STEPS,flush=True)
    shared.readout.atomic_save(final,{a:h.state_dict() for a,h in heads.items()})
    shared.write(OUT/'training_summary.json',dict(trace=trace,checkpoint_sha256=shared.sha(final)))
    return heads


@torch.inference_mode()
def transform(values,arm,basis,heads):
    if arm=='boq':
        return values
    mean=basis['mean'].cuda()
    if arm=='centered':
        return F.normalize(values-mean,dim=-1)
    if arm in ('pca','whitened'):
        matrix=basis['basis' if arm=='pca' else 'whiten'].cuda()
        return F.normalize((values-mean)@matrix,dim=-1)
    return torch.cat([heads[arm](part) for part in values.split(256)])


@torch.inference_mode()
def search(features,q,g,ground_truth,coords=None):
    bank=features[g]
    predictions=[]
    for start in range(0,len(q),64):
        sl=slice(start,start+64)
        scores=features[q[sl]]@bank.T
        if coords is not None:
            allowed=distance_metres(coords[q[sl]],coords[g])>=25.
            for i,gt in enumerate(ground_truth[start:start+len(scores)]):
                allowed[i,gt]=True
            scores.masked_fill_(~torch.from_numpy(allowed).cuda(),-torch.inf)
        predictions.extend(scores.topk(20,dim=1).indices.cpu().tolist())
    predictions=np.asarray(predictions)
    hits=np.asarray([[np.isin(row[:k],gt).any() for k in (1,5,10,20)]
                     for row,gt in zip(predictions,ground_truth)])
    return dict(correct=int(hits[:,0].sum()),queries=len(hits),outcomes=hits[:,0].tolist(),
                recall=hits.mean(0).tolist(),predictions=predictions.tolist())


def compare(metrics):
    return dict(counts={a:r['correct'] for a,r in metrics.items()},
        recall={a:r['recall'] for a,r in metrics.items()},
        rank_vs={a:shared.exact_paired(metrics[a]['outcomes'],metrics['metric_rank']['outcomes'])
                 for a in ('boq','pca','whitened','metric_ms')},
        pca_vs_boq=shared.exact_paired(metrics['boq']['outcomes'],metrics['pca']['outcomes']),
        ms_vs_pca=shared.exact_paired(metrics['pca']['outcomes'],metrics['metric_ms']['outcomes']))


@torch.inference_mode()
def evaluate(tag,values,q,g,ground_truth,basis,heads,coords=None,archived=None):
    folder=OUT/tag
    shared.open_contract(folder,dict(parent=shared.sha(OUT/'contract.json'),
        heads=shared.sha(OUT/'heads.pt'),basis=shared.sha(OUT/'basis.pt'),images=len(values)),True)
    if (folder/'completed.json').exists():
        shared.verify(folder)
        return shared.read(folder/'comparison.json')
    features=torch.from_numpy(values).cuda()
    metrics={}
    for arm in ARMS:
        path=folder/f'{arm}.json'
        if path.exists():
            metrics[arm]=shared.read(path)
            continue
        encoded=transform(features,arm,basis,heads)
        metrics[arm]=search(encoded,q,g,ground_truth,coords)
        if arm=='boq' and archived is not None and metrics[arm]['outcomes']!=archived:
            raise ValueError('A1+B baseline retrieval identity changed')
        shared.write(path,metrics[arm])
        shared.write(OUT/'progress.json',dict(phase='evaluation',dataset=tag,arm=arm))
        print('EVAL',tag,arm,metrics[arm]['correct'],flush=True)
        del encoded
    result=compare(metrics)
    shared.write(folder/'comparison.json',result)
    shared.seal(folder)
    return result


def evaluation_banks(basis,heads):
    results={}
    for ds in shared.retrieval.benchmark_datasets(322):
        tag=f'{ds.dataset_name}_322'
        source=PUBLIC/tag
        if shared.verify(source)['data']!=shared.retrieval.metadata(ds):
            raise ValueError('Public benchmark metadata changed')
        bank=np.empty((len(ds),12288),np.float32)
        if shared.retrieval.load_shards(source/'boq',len(ds),bank)!=len(ds):
            raise ValueError('Incomplete archived A1+B public descriptors')
        q=np.arange(ds.num_references,len(ds))
        g=np.arange(ds.num_references)
        old=shared.read(source/'boq.json')['outcomes']
        results[tag]=evaluate(tag,bank,q,g,ds.ground_truth,basis,heads,archived=old)
        del bank
    plan=shared.read(GSV/'contract.json')['plan']
    bank=np.empty((plan['rows'],12288),np.float32)
    coords=np.empty((plan['rows'],2),np.float64)
    seen=np.zeros(plan['rows'],bool)
    for f in sorted((GSV/'gsv_cache').glob('*.pt')):
        entry=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
        ids=entry['indices'].numpy()
        if seen[ids].any():
            raise ValueError('Duplicate GSV descriptor rows')
        bank[ids]=entry['base'].numpy()
        coords[ids]=entry['coords'].numpy()
        seen[ids]=True
    if not seen.all():
        raise ValueError('Incomplete GSV reference descriptors')
    q,g=[np.asarray(plan[key]) for key in ('query_rows','gallery_rows')]
    positive=np.asarray(plan['positive_gallery_indices'])
    with np.load(GSV.with_name('chapter3_c_reliability_inputs_v1.npz'),allow_pickle=False) as z:
        archived=(z['candidates'][:,0]==positive).tolist()
    results['gsv_development']=evaluate('gsv_development',bank,q,g,[[int(i)] for i in positive],
                                       basis,heads,coords,archived)
    subset=shared.audit_query_subset()
    rows={a:shared.read(OUT/'pitts30k-val_322'/f'{a}.json')['outcomes'] for a in ARMS}
    short={a:[values[i] for i in subset] for a,values in rows.items()}
    shared.write(OUT/'comparison.json',dict(metrics=results,
        yaw_subset=dict(counts={a:sum(v) for a,v in short.items()},
            rank_vs={a:shared.exact_paired(short[a],short['metric_rank']) for a in ('boq','pca','metric_ms')}),
        exploratory=True))


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free<8192 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected configured GPU with at least 8 GiB free; actual {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.3,0)
        args=shared.rules.settings(True)
        _,_,source=shared.rules.context(args)
        cache=shared.read(CACHE/'contract.json')
        schedule=source['config']['schedule'][:BATCHES]
        if schedule!=cache['train_schedule'] or cache['a1']!=shared.sha(shared.budget.ARM/'completed.json'):
            raise ValueError('Training cache schedule or frozen A1 identity differs')
        if cache['b_uniform']!=shared.sha(shared.readout.B_REFERENCE/'completed.json'):
            raise ValueError('Frozen B source differs')
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),source=shared.sha(CACHE/'contract.json'),
            arms=list(ARMS),dimension=DIM,batches=BATCHES,steps=STEPS,
            refresh=REFRESH,learning_rate=1e-5,rank='All training queries, current best positive and GPS-safe hardest negative',
            seed=shared.readout.SEED),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        print('GPU ready',free,f'MiB; train-only {DIM}-d compressed metric study',flush=True)
        data=training_bank(schedule)
        values=data['values'].cuda()
        basis=fit_basis(values)
        heads=fit_heads(values,data,basis)
        del values
        evaluation_banks(basis,heads)
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
