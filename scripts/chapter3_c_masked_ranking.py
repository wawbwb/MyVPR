"""Paired quadrant occlusion and clean-ranking recovery with frozen A+B and gallery."""
import copy
import fcntl
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_spatial_relation as spatial
from scripts import chapter3_c_view_teacher as prior

s=prior.s
OUT=Path('logs/chapter3_c_masked_ranking_v1')


@torch.inference_mode()
def obtain(model,bank):
    # All training-cache maps have a 20x20 grid. Each mask removes exactly 100 cells.
    seen={}
    folders=spatial.OUT/'training_cache'
    for i in range(64):
        path=folders/f'{i:04d}.pt'
        assert s.sha(path)==s.read(path.with_suffix('.json'))['sha256']
        row=torch.load(path,weights_only=True,mmap=True)
        ids=bank['batches'][i]
        torch.testing.assert_close(row['base'],bank['values'][ids],rtol=1e-5,atol=2e-6)
        for start in range(0,len(ids),4):
            rows=ids[start:start+4]
            if int(rows[0]) in seen:
                continue
            v=row['features'][start:start+4].cuda()
            assert v.shape[-2:]==(20,20)
            agg=model.visual.aggregator
            # Read clean last-block attention from exactly the same BoQ token layout.
            x=agg.proj_c(s.context.native_feature_layout(v))
            x=agg.norm_input(x.flatten(2).transpose(1,2))
            x,_,_=agg.boqs[0](x)
            last=agg.boqs[1]
            x=last.encoder(x)
            q=last.queries.repeat(len(x),1,1)
            q=last.norm_q(q+last.self_attn(q,q,q)[0])
            _,weights=last.cross_attn(q,x,x,average_attn_weights=False)
            heat=weights.mean((1,2)).reshape(-1,2,10,2,10).sum((2,4)).reshape(-1,4)
            high=heat.argmax(1)
            random=torch.tensor([np.random.default_rng(42000+int(j)).integers(4) for j in rows],device=v.device)
            grid=(torch.arange(20,device=v.device)[:,None]//10)*2+torch.arange(20,device=v.device)[None,:]//10
            for role,where in [('high',high),('random',random)]:
                masked=v.masked_fill((grid==where[:,None,None])[:,None],0.)
                desc=model.readout(masked.contiguous()).cpu()
                for j,d in zip(rows.tolist(),desc):
                    seen.setdefault(j,{})[role]=d
    rows=torch.tensor(sorted(seen))
    return rows,{k:torch.stack([seen[j][k] for j in rows.tolist()]) for k in ('high','random')}


def subset(rows,features,places):
    select=torch.isin(rows//4,places)&(rows%4!=3)
    return rows[select],{k:v[select] for k,v in features.items()}


def ranking(z,db,truth,safe):
    scores=z@db.T
    target=scores.gather(1,truth[:,None])
    return (1+((scores>target)&safe).sum(1)).numpy()


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=s.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        if free<4096 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise RuntimeError(f'GPU availability {free}')
        torch.cuda.set_per_process_memory_fraction(.15)
        path=prior.metric.OUT/'training_bank.pt'
        assert s.sha(path)==s.read(prior.metric.OUT/'training_bank.json')['sha256']
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(spatial.OUT/'completed.json'),
                        seed=42,occlusion=.25,steps=256),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        bank=torch.load(path,weights_only=True,mmap=True)
        model=s.intervention.build(s.rules.settings(True),torch.device('cuda'))
        rows,maps=obtain(model,bank)
        places=torch.unique(rows//4)
        rng=np.random.default_rng(42)
        split=int(.6*len(places))
        p=places[rng.permutation(len(places))]
        train,hold=p[:split],p[split:]
        maps['clean']=bank['values'][rows]
        tr,train_z=subset(rows,maps,train)
        val,val_z=subset(rows,maps,hold)
        assert len(val)==3*len(hold) and len(tr)==3*len(train)
        # Exclude training places from the entire validation gallery.
        gallery=torch.arange(len(bank['values'])//4)
        gallery=gallery[~torch.isin(gallery,train)]
        refs=4*gallery+3
        truth=torch.searchsorted(gallery,val//4)
        assert torch.equal(gallery[truth],val//4)
        db=bank['values'][refs]
        safe=torch.from_numpy(prior.graph.distance_metres(bank['coords'][val].numpy(),bank['coords'][refs].numpy())>=25.)
        safe.scatter_(1,truth[:,None],False)
        ranks={k:ranking(z,db,truth,safe) for k,z in val_z.items()}
        results={k:dict(correct=int((r==1).sum()),mrr=float((1/r).mean()),mean_rank=float(r.mean())) for k,r in ranks.items()}
        diff=(1/ranks['random']-1/ranks['high']).reshape(-1,3).mean(1)
        boot=diff[rng.integers(len(hold),size=(3000,len(hold)))].mean(1)
        ci=np.quantile(boot,[.025,.975]).tolist()
        diag=dict(train_places=len(train),val_places=len(hold),queries=len(val),gallery=len(refs),
                  baseline=results.copy(),random_minus_high_mrr_ci=ci)
        print('MASK DIAGNOSTIC',diag,flush=True)
        if ci[0]>0:
            torch.manual_seed(42)
            initial=prior.Head()
            models=torch.nn.ModuleDict({k:copy.deepcopy(initial) for k in ('clean','random','high')})
            opt=torch.optim.AdamW(models.parameters(),lr=.0005,weight_decay=.0001)
            tdb=bank['values'][train*4+3]
            teacher=train_z['clean']@tdb.T
            ok=torch.from_numpy(prior.graph.distance_metres(bank['coords'][tr].numpy(),bank['coords'][train*4+3].numpy())>=25.)
            ok|=(tr[:,None]//4==train[None,:])
            for step in range(256):
                ix=rng.choice(len(tr),64,replace=False)
                valid=ok[ix]
                logits=(teacher[ix]/.05).masked_fill(~valid,-1e4)
                target=logits.softmax(1)
                opt.zero_grad(set_to_none=True)
                for k,head in models.items():
                    pred=head(train_z[k][ix])
                    sim=(pred@tdb.T/.05).masked_fill(~valid,-1e4)
                    loss=F.kl_div(sim.log_softmax(1),target,reduction='batchmean')+.1*(1-(pred*train_z['clean'][ix]).sum(1)).mean()
                    if not loss.isfinite():
                        raise ValueError('Nonfinite recovery loss')
                    loss.backward()
                opt.step()
            s.readout.atomic_save(OUT/'heads.pt',models.state_dict())
            with torch.no_grad():
                for k,head in models.items():
                    for mask,z in val_z.items():
                        name=k+'_on_'+mask
                        rr=ranking(torch.cat([head(v) for v in z.split(128)]),db,truth,safe)
                        ranks[name]=rr
                        results[name]=dict(correct=int((rr==1).sum()),mrr=float((1/rr).mean()),
                                           paired=s.exact_paired((ranks[mask]==1).tolist(),(rr==1).tolist()))
        np.savez_compressed(OUT/'query_ranks.npz',ids=val.numpy(),**ranks)
        s.write(OUT/'comparison.json',dict(diagnostic=diag,metrics=results))
        s.seal(OUT)
        s.verify(OUT)


if __name__=='__main__':
    main()
