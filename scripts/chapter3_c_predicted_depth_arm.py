"""Complete the frozen-depth factorial with the L12-predicted component only."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d
s=d.s
OUT=Path('logs/chapter3_c_predicted_depth_arm_v1')


@torch.no_grad()
def extract(images,cap,model,proj,pred):
    _,last=cap(images)
    z=(F.layer_norm(last.permute(0,2,3,1),(768,))@proj).permute(0,3,1,2).contiguous()
    estimate=F.conv2d(torch.cat((z,d.neighbor(z)),1),*pred)
    _,_,raw=model.neck((last,last,last))
    b=s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
    return last,b,estimate


def forward(h,model,last,b,estimate):
    length=b.norm(dim=1,keepdim=True)
    v=b+h(estimate)*length/(768**.5)
    delta=v*(length/v.norm(dim=1,keepdim=True).clamp_min(1e-12))
    return model.readout((last+delta).contiguous()),delta


def train(h,model,rows,train,bank):
    rng=np.random.default_rng(42)
    avg=F.normalize(bank['values'][(train[:,None]*4+torch.arange(4))].mean(1).cuda())
    sim=avg@avg.T
    sim.fill_diagonal_(-torch.inf)
    hard=sim.topk(10).indices.cpu().numpy()
    opt=torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.0001)
    trace=[]
    for step in range(d.STEPS):
        anchor=rng.choice(len(train),4,replace=False)
        ix=np.unique(np.r_[anchor,[rng.choice(hard[i]) for i in anchor]])
        pairs=np.stack([rng.choice(4,2,replace=False) for _ in ix])
        batch=d.gather(rows,np.tile(ix,2),pairs.T.flatten())
        chunks=list(zip(*(v.split(2) for v in batch)))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            features=torch.cat([forward(h,model,*v)[0] for v in chunks])
        features.requires_grad_(True)
        q,r=features.chunk(2)
        logits=q@r.T/.05
        ids=torch.arange(len(q),device='cuda')
        loss=.5*(F.cross_entropy(logits,ids)+F.cross_entropy(logits.T,ids))
        grad,=torch.autograd.grad(loss,features)
        for v,g in zip(chunks,grad.split(2)):
            desc,_=forward(h,model,*v)
            desc.backward(g)
        torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (0,63,127,191,255):
            trace.append([step+1,float(loss.detach())])
            print('step',trace[-1],flush=True)
    return trace


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.065)
    assert torch.cuda.mem_get_info()[0]>2150*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.verify(d.OUT)
    f=d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(d.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(d.OUT/'completed.json'),seed=42,
                    steps=d.STEPS,microbatch=2),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    torch.manual_seed(42)
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    places=p[np.random.default_rng(42).permutation(len(p))[:int(.6*len(p))]]
    allp=torch.arange(len(bank['values'])//4)
    gal=allp[~torch.isin(allp,places)]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=d.prev.LayerCapture(model.visual.backbone,(12,))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    labels={int(r)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for r,label in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    h=d.init()['direct']
    predictor=torch.load(d.OUT/'heads.pt',weights_only=True)['predictor']
    weights=OUT/'predicted.pt'
    if not weights.exists():
        rows=[]
        for place,(imgs,_,meta) in zip(places.tolist(),d.loader(places,ds,labels)):
            sl=slice(4*place,4*place+4)
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][sl],atol=0,rtol=0)
            data=extract(imgs[0].cuda(),cap,model,proj,predictor)
            with torch.no_grad():
                desc,delta=forward(h,model,*data)
                assert torch.equal(data[1],delta)
                torch.testing.assert_close(desc.cpu(),bank['values'][sl],atol=.00003,rtol=.001)
            rows.append(tuple(v.cpu() for v in data))
        trace=train(h,model,rows,places,bank)
        assert abs(trace[0][1]-s.read(d.OUT/'trace.json')[0][1]['direct'][0])<1e-5
        s.write(OUT/'trace.json',trace)
        s.readout.atomic_save(weights,h.state_dict())
        del rows
    h.load_state_dict(torch.load(weights,weights_only=True))
    h.eval()
    old=np.load(d.OUT/'ranks.npz')
    parts=[]
    with torch.no_grad():
        for i,group in enumerate(gal.split(80)):
            path=OUT/f'shard_{i:02}.pt'
            if not path.exists():
                desc=[]
                err=0.
                for p,(imgs,_,meta) in zip(group.tolist(),d.loader(group,ds,labels)):
                    sl=slice(4*p,4*p+4)
                    torch.testing.assert_close(meta['coordinates'][0],bank['coords'][sl],atol=0,rtol=0)
                    last,b,z=extract(imgs[0].cuda(),cap,model,proj,predictor)
                    torch.testing.assert_close(model.readout((last+b).contiguous()).cpu(),bank['values'][sl],atol=.00003,rtol=.001)
                    value,delta=forward(h,model,last,b,z)
                    err=max(err,float(((delta.norm(dim=1)-b.norm(dim=1)).abs()/b.norm(dim=1).clamp_min(1e-12)).max()))
                    desc.append(value.cpu())
                assert err<1e-5
                s.readout.atomic_save(path,dict(desc=torch.cat(desc),error=err))
            parts.append(torch.load(path,mmap=True,weights_only=True))
            print('shard',i+1,flush=True)
    cap.close()
    gt=torch.arange(len(gal)).repeat_interleave(3)
    def score(v):
        db=v[3::4].cuda()
        q=v.reshape(len(gal),4,-1)[:,:3].reshape(-1,v.shape[-1])
        return torch.cat([(x.cuda()@db.T).cpu() for x in q.split(64)])
    base=score(bank['values'][(4*gal[:,None]+torch.arange(4)).flatten()])
    assert np.array_equal(d.prev.ranks(base,gt),old['zero'])
    ix=torch.arange(len(gt))
    base[ix,gt]=-torch.inf
    rival=base.argmax(1)
    del base
    stats={}
    for arm in ('predicted','zero','last','direct','residual'):
        v=(torch.cat([c['desc'] for c in parts]) if arm=='predicted' else torch.cat([torch.load(d.OUT/f'shard_{i:02}.pt',mmap=True,weights_only=True)['desc'][arm] for i in range(len(parts))]))
        scores=score(v)
        rank=d.prev.ranks(scores,gt)
        if arm!='predicted':
            assert np.array_equal(rank,old[arm])
        stats[arm]=(rank,(scores[ix,gt]-scores[ix,rival]).numpy())
    result=dict(parameters=sum(v.numel() for v in h.parameters()),budget_error=max(p['error'] for p in parts))
    for name,sel in [('cal',old['cal']),('test',~old['cal'])]:
        out={}
        for arm,(rank,margin) in stats.items():
            out[arm]=d.prev.metrics(old['zero'][sel],rank[sel])
            delta=(margin-stats['zero'][1])[sel]
            out[arm]['margin_gain']=float(delta.mean())
            diff=(stats['predicted'][1]-margin)[sel]
            out[arm]['predicted_minus_arm_margin_ci']=(np.array(d.head.freq.interval(diff))/100).tolist()
            out[arm]['predicted_minus_arm_R1_ci_pp']=d.head.freq.interval((stats['predicted'][0][sel]<=1).astype(float)-(rank[sel]<=1))
        result[name]=out
    s.write(OUT/'summary.json',result)
    np.savez_compressed(OUT/'queries.npz',cal=old['cal'],**{k+'_ranks':v[0] for k,v in stats.items()},**{k+'_margins':v[1] for k,v in stats.items()})
    s.seal(OUT)
    s.verify(OUT)
    print(result,flush=True)


if __name__=='__main__':
    main()
