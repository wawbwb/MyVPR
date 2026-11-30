"""Held-out five-view diagnostic of teacher choice against a fixed GPS-safe negative."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_overlap_teacher as previous

s,graph=previous.s,previous.graph
OUT=Path('logs/chapter3_c_teacher_margin_audit_v1')
PLACES=512


def select(data,indices,used):
    rng=np.random.default_rng(42)
    rows=[]
    for index in rng.permutation(len(indices)):
        if index in used:
            continue
        place=data.places_ids[indices[index]]
        frame=data.dataframe.loc[place]
        choices={}
        for _,row in frame.iterrows():
            path=str(data.base_path/'Images'/row['city_id']/data.get_img_name(row))
            choices[path]=[float(row['lat']),float(row['lon'])]
        if len(choices)<5:
            continue
        paths=rng.choice(sorted(choices),5,replace=False).tolist()
        rows.append(dict(index=int(index),place=int(place),paths=paths,coords=[choices[p] for p in paths]))
        if len(rows)==PLACES:
            break
    assert len(rows)==PLACES and len({p for r in rows for p in r['paths']})==5*PLACES
    return rows


@torch.inference_mode()
def encode(args,data,rows):
    model=s.intervention.build(args,torch.device('cuda'))
    agg=model.visual.aggregator
    d=agg.norm_input.normalized_shape[0]
    rng=torch.Generator().manual_seed(s.readout.SEED)
    proj=torch.linalg.qr(torch.randn(d,64,generator=rng),mode='reduced').Q.cuda()
    values,tokens=[],[]
    for row in rows:
        images=torch.stack([data.transform(data.image_loader(Path(p))) for p in row['paths']])
        z,packed=s.context.frozen_forward(model,proj,images)
        grid=packed[:,:400*64].reshape(5,20,20,64).permute(0,3,1,2)
        tokens.append(F.normalize(F.avg_pool2d(grid,2).flatten(2).transpose(1,2),dim=-1).cpu())
        values.append(z.cpu())
    return torch.stack(values),torch.stack(tokens)


def summarize(x):
    means=x.reshape(PLACES,4).mean(1).numpy()
    draws=np.random.default_rng(123).integers(PLACES,size=(3000,PLACES))
    return [float(means.mean()),*np.quantile(means[draws].mean(1),[.025,.975]).tolist()]


def diagnostic(z,tokens,rows,bank):
    q=z[:,:4].reshape(-1,z.shape[-1])
    pos=z[:,4].repeat_interleave(4,dim=0)
    # One gallery reference per place. Add the previous teacher-training places as distractors.
    gallery=torch.cat([z[:,4],bank['values'][3::4]])
    coordinates=np.asarray([r['coords'] for r in rows])
    gc=np.concatenate([coordinates[:,4],bank['coords'][3::4].numpy()])
    qc=coordinates[:,:4].reshape(-1,2)
    neg_ids=[]
    for i in range(0,len(q),64):
        allowed=graph.distance_metres(qc[i:i+64],gc)>=25
        allowed[np.arange(len(allowed)),np.arange(i,i+len(allowed))//4]=False
        assert allowed.any(1).all()
        neg_ids.append((q[i:i+64]@gallery.T).masked_fill(~torch.from_numpy(allowed),-torch.inf).argmax(1))
    neg_ids=torch.cat(neg_ids)
    neg=gallery[neg_ids]
    choices=torch.arange(4).expand(4,4)[~torch.eye(4,dtype=torch.bool)].reshape(4,3)
    ts=z[:,choices].reshape(len(q),3,-1)
    coverage=torch.empty(PLACES,4,3)
    for v in range(4):
        for j,k in enumerate(choices[v]):
            sim=tokens[:,v]@tokens[:,k].transpose(1,2)
            coverage[:,v,j]=(sim.argmax(1).gather(1,sim.argmax(2))==torch.arange(100)).float().mean(1)
    cov=coverage.reshape(-1,3)
    diff=pos-neg
    base=(q*diff).sum(1)
    # A descriptor-space interpolation isolates the teacher direction; no fitted head.
    updates=F.normalize(.9*q[:,None]+.1*ts,dim=-1)
    gain=(updates*diff[:,None]).sum(-1)-base[:,None]
    def top(scores):
        mask=(scores==scores.amax(1,keepdim=True)).float()
        return mask/mask.sum(1,keepdim=True)
    best=top(gain)
    equal=torch.full_like(cov,1/3)
    # Negative-aware score has access to the mined negative but never the positive reference.
    separation=(q[:,None]*ts).sum(-1)-(neg[:,None]*ts).sum(-1)
    result={}
    for name,weights in [('random',equal),('coverage',top(cov)),('neg_aware',top(separation)),('oracle',best)]:
        expected=(weights*gain).sum(1)
        result[name]=dict(best_hit=summarize((weights*(best>0)).sum(1)),gain=summarize(expected),
                          advantage_over_random=summarize(expected-gain.mean(1)))
    result['queries']=len(q)
    result['base_misranked']=int((base<=0).sum())
    result['coverage_tied_top']=int(((cov==cov.amax(1,keepdim=True)).sum(1)>1).sum())
    result['hardest_negative_gallery']=len(gallery)
    np.savez_compressed(OUT/'per_query.npz',negative=neg_ids.numpy(),coverage=cov.numpy(),
                        gains=gain.numpy(),negative_aware=separation.numpy(),base_margin=base.numpy())
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=s.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        if free<4600 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise RuntimeError(f'GPU availability: {free}')
        torch.cuda.set_per_process_memory_fraction(.16)
        args=s.rules.settings(True)
        data,cache,source=s.rules.context(args)
        schedule=source['config']['schedule'][:previous.prior.STEPS]
        assert schedule==s.read(previous.prior.metric.CACHE/'contract.json')['train_schedule'][:len(schedule)]
        used={p for batch in schedule for p in batch}
        assert len(used)==3368
        rows=select(data,cache['train_indices'],used)
        src=previous.prior.metric.OUT/'training_bank.pt'
        assert s.sha(src)==s.read(previous.prior.metric.OUT/'training_bank.json')['sha256']
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),parent=s.sha(previous.OUT/'completed.json'),
            mix=.1,seed=42,bootstrap=3000,places=rows),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        print('SELECTED',len(rows),'disjoint five-view places',flush=True)
        z,t=encode(args,data,rows)
        result=diagnostic(z,t,rows,torch.load(src,weights_only=True,mmap=True))
        s.write(OUT/'summary.json',result)
        s.seal(OUT)
        s.verify(OUT)
        print(result,flush=True)


if __name__=='__main__':
    main()
