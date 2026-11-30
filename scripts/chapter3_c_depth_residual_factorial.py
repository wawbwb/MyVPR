"""Prospective matched C factorial: last-only, direct cross-depth and frozen prediction residual."""
import copy
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_single_view_repeat_head as head
s,prev=head.s,head.prev
OUT=Path('logs/chapter3_c_depth_residual_factorial_v1')
ARMS=('last','direct','residual')
STEPS=256


def neighbor(x):
    p=F.pad(x,(1,1,1,1),mode='replicate')
    return .25*(p[:,:,:-2,1:-1]+p[:,:,2:,1:-1]+p[:,:,1:-1,:-2]+p[:,:,1:-1,2:])


@torch.no_grad()
def features(images,cap,model,proj):
    maps,last=cap(images)
    z=[(F.layer_norm(maps[k].permute(0,2,3,1),(768,))@proj).permute(0,3,1,2).contiguous() for k in (12,8,10)]
    _,_,raw=model.neck((last,last,last))
    allocated=s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
    return last,allocated,torch.cat(z,1)


def loader(groups,ds,labels):
    return DataLoader(Subset(ds,[labels[int(p)] for p in groups]),batch_size=1,num_workers=2)


def fit_predictor(samples):
    # Same one-view, interior-cell ridge estimator as the development probe.
    xs,ys=[],[]
    for _,_,feat in samples:
        x,y=feat[:1].cuda().float().split((96,192),1)
        xs.append(torch.cat((x,neighbor(x)),1)[:,:,1:-1,1:-1].flatten(2)[0].T)
        ys.append(y[:,:,1:-1,1:-1].flatten(2)[0].T)
    x,y=torch.cat(xs),torch.cat(ys)
    xm,ym=x.mean(0),y.mean(0)
    x=x-xm
    gram=x.T@x
    w=torch.linalg.solve(gram+.001*gram.diag().mean()*torch.eye(192,device='cuda'),x.T@(y-ym))
    return w.T.contiguous()[:,:,None,None],ym-xm@w


def branch_input(arm,z,predictor):
    x,y=z.split((96,192),1)
    if arm=='last':
        return torch.cat((x,x),1)
    if arm=='direct':
        return y
    return y-F.conv2d(torch.cat((x,neighbor(x)),1),*predictor)


def forward(arm,h,model,last,b,z,predictor):
    length=b.norm(dim=1,keepdim=True)
    update=h(branch_input(arm,z,predictor))*length/(768**.5)
    v=b+update
    # Rotate the existing patch update, keeping each already allocated B length.
    scale=length/v.norm(dim=1,keepdim=True).clamp_min(1e-12)
    delta=v*scale
    desc=model.readout((last+delta).contiguous())
    return desc,delta


def init():
    h=nn.Sequential(nn.Conv2d(192,64,1),nn.Conv2d(64,64,3,padding=1,groups=64),
                    nn.GELU(),nn.Conv2d(64,768,1,bias=False))
    nn.init.zeros_(h[-1].weight)
    return nn.ModuleDict({k:copy.deepcopy(h) for k in ARMS}).cuda()


def gather(rows,ix,views):
    return [torch.stack([rows[i][j][v] for i,v in zip(ix,views)]).cuda().float() for j in range(3)]


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.24)
    assert torch.cuda.mem_get_info()[0]>7000*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42)
    f=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(head.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(f),seed=42,
        steps=STEPS,lr=.001,arms=list(ARMS),baseline='frozen A+B',selection='fixed last step; R1 primary, R10 secondary'),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    train=p[np.random.default_rng(42).permutation(len(p))[:int(.6*len(p))]]
    allp=torch.arange(len(bank['values'])//4)
    gal=allp[~torch.isin(allp,train)]
    old=np.load(head.OUT/'query_ranks.npz')
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    labels={int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=head.freq.audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    heads=init()
    weights=OUT/'heads.pt'
    if not weights.exists():
        rows=[]
        for place,(imgs,_,meta) in zip(train.tolist(),loader(train,ds,labels)):
            sl=slice(4*place,4*place+4)
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][sl],atol=0,rtol=0)
            vals=features(imgs[0].cuda(),cap,model,proj)
            with torch.no_grad():
                last,b,z=vals
                d=model.readout((last+b).contiguous())
                torch.testing.assert_close(d.cpu(),bank['values'][sl],rtol=.001,atol=.00003)
            rows.append(tuple(v.cpu() for v in vals))
        fit_ids=np.random.default_rng(2381).permutation(len(train))[:192]
        predictor=fit_predictor([rows[i] for i in fit_ids])
        with torch.no_grad():
            for arm,h in heads.items():
                d0,delta=forward(arm,h,model,last,b,z,predictor)
                assert torch.equal(delta,b) and torch.equal(d0,d)
        print('initialized exact identity; train places',len(train),flush=True)
        opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
        rng=np.random.default_rng(42)
        avg=F.normalize(bank['values'][(train[:,None]*4+torch.arange(4))].mean(1).cuda())
        sim=avg@avg.T
        sim.fill_diagonal_(-torch.inf)
        hard=sim.topk(10).indices.cpu().numpy()
        trace=[]
        for step in range(STEPS):
            anchor=rng.choice(len(train),4,replace=False)
            ix=np.unique(np.r_[anchor,[rng.choice(hard[i]) for i in anchor]])
            pairs=np.stack([rng.choice(4,2,replace=False) for _ in ix])
            last,b,z=gather(rows,np.tile(ix,2),pairs.T.flatten())
            opt.zero_grad(set_to_none=True)
            log={}
            for arm,h in heads.items():
                desc,delta=forward(arm,h,model,last,b,z,predictor)
                q,r=desc.chunk(2)
                score=q@r.T/.05
                ids=torch.arange(len(q),device='cuda')
                loss=.5*(F.cross_entropy(score,ids)+F.cross_entropy(score.T,ids))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
                log[arm]=[float(loss.detach()),float((delta.detach()-b).norm()/b.norm())]
            opt.step()
            if step in (0,63,127,191,255):
                trace.append([step+1,log])
                print('step',step+1,log,flush=True)
        s.readout.atomic_save(weights,dict(state=heads.state_dict(),predictor=predictor))
        s.write(OUT/'trace.json',trace)
        del rows
    state=torch.load(weights,weights_only=True)
    heads.load_state_dict(state['state'])
    heads.eval()
    predictor=state['predictor']
    chunks=[]
    with torch.no_grad():
        identity=init().eval()
        for i,group in enumerate(gal.split(80)):
            shard=OUT/f'shard_{i:02}.pt'
            if not shard.exists():
                desc={k:[] for k in ('zero',*ARMS)}
                budget_error=0.
                for place,(imgs,_,meta) in zip(group.tolist(),loader(group,ds,labels)):
                    sl=slice(4*place,4*place+4)
                    torch.testing.assert_close(meta['coordinates'][0],bank['coords'][sl],rtol=0,atol=0)
                    last,b,z=features(imgs[0].cuda(),cap,model,proj)
                    d0,zero=forward('residual',identity['residual'],model,last,b,z,predictor)
                    assert torch.equal(zero,b)
                    torch.testing.assert_close(d0.cpu(),bank['values'][sl],atol=.00003,rtol=.001)
                    desc['zero'].append(d0.cpu())
                    for arm,h in heads.items():
                        d,delta=forward(arm,h,model,last,b,z,predictor)
                        err=(delta.norm(dim=1)-b.norm(dim=1)).abs()/b.norm(dim=1).clamp_min(1e-12)
                        budget_error=max(budget_error,float(err.max()))
                        desc[arm].append(d.cpu())
                assert budget_error<1e-5
                s.readout.atomic_save(shard,dict(desc={k:torch.cat(v) for k,v in desc.items()},error=budget_error))
            chunks.append(torch.load(shard,mmap=True,weights_only=True))
            print('shard',i+1,flush=True)
    cap.close()
    gt=torch.arange(len(gal)).repeat_interleave(3)
    ranks={}
    for arm in ('zero',*ARMS):
        v=torch.cat([c['desc'][arm] for c in chunks])
        db=v[3::4].cuda()
        q=v.reshape(len(gal),4,-1)[:,:3].reshape(-1,v.shape[-1])
        ranks[arm]=np.concatenate([prev.ranks(x.cuda()@db.T,t) for x,t in zip(q.split(64),gt.split(64))])
    assert np.array_equal(old['base'],ranks['zero'])
    report=dict(parameters=sum(x.numel() for x in heads['direct'].parameters()),budget_error=max(c['error'] for c in chunks))
    for name,sel in [('cal',old['cal']),('test',~old['cal'])]:
        out={k:prev.metrics(old['base'][sel],rr[sel]) for k,rr in ranks.items()}
        for ref in ('zero','last','direct'):
            out['residual_vs_'+ref+'_ci_pp']={str(k):head.freq.interval((ranks['residual'][sel]<=k).astype(float)-(ranks[ref][sel]<=k)) for k in (1,10)}
        report[name]=out
    s.write(OUT/'summary.json',report)
    np.savez_compressed(OUT/'ranks.npz',cal=old['cal'],**ranks)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
