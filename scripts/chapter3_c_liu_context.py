"""Matched Liu-inspired directional-context residual heads for frozen A+B."""
import os
import sys
import copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d
from scripts import chapter3_c_predicted_depth_arm as predicted
s=d.s
OUT=Path('logs/chapter3_c_liu_context_v1')
ARMS = ('local', 'global', 'axial')


class ContextHead(torch.nn.Module):
    def __init__(self, head, projection, mode):
        super().__init__()
        self.head = copy.deepcopy(head)
        self.context = copy.deepcopy(projection)
        self.mode = mode

    def forward(self, inputs):
        project, depthwise, activate, expand = self.head
        x = project(inputs)
        # A grouped pointwise projection gives each half its own learned map.
        if self.mode == 'local':
            context = self.context(x)
        elif self.mode == 'global':
            context = self.context(x.mean(dim=(2, 3), keepdim=True))
        else:
            rows, columns = x.chunk(2, dim=1)
            row_weight, column_weight = self.context.weight.chunk(2)
            row_bias, column_bias = self.context.bias.chunk(2)
            rows = F.conv2d(rows.mean(dim=3, keepdim=True), row_weight, row_bias)
            columns = F.conv2d(columns.mean(dim=2, keepdim=True), column_weight, column_bias)
            context = torch.cat(torch.broadcast_tensors(rows, columns), dim=1)
        return expand(activate(depthwise(x) + context))


def forward(k,h,model,last,b,z):
    return predicted.forward(h,model,last,b,z[:,96:])


def fit(heads,model,rows,train,bank):
    rng=np.random.default_rng(42)
    avg=F.normalize(bank['values'][(train[:,None]*4+torch.arange(4))].mean(1).cuda())
    sim=avg@avg.T
    sim.fill_diagonal_(-torch.inf)
    hard=sim.topk(10).indices.cpu().numpy()
    opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    trace=[]
    for step in range(d.STEPS):
        anchor=rng.choice(len(train),4,replace=False)
        ix=np.unique(np.r_[anchor,[rng.choice(hard[i]) for i in anchor]])
        pairs=np.stack([rng.choice(4,2,replace=False) for _ in ix])
        batch=d.gather(rows,np.tile(ix,2),pairs.T.flatten())
        chunks=list(zip(*(v.split(2) for v in batch)))
        opt.zero_grad(set_to_none=True)
        losses={}
        for k,h in heads.items():
            with torch.no_grad():
                features=torch.cat([forward(k,h,model,*v)[0] for v in chunks])
            features.requires_grad_(True)
            q,r=features.chunk(2)
            logits=q@r.T/.05
            ids=torch.arange(len(q),device='cuda')
            loss=.5*(F.cross_entropy(logits,ids)+F.cross_entropy(logits.T,ids))
            grad,=torch.autograd.grad(loss,features)
            for v,g in zip(chunks,grad.split(2)):
                desc,_=forward(k,h,model,*v)
                desc.backward(g)
            torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
            losses[k]=float(loss.detach())
        opt.step()
        if step in (0,63,127,191,255):
            trace.append([step+1,losses])
            print('step',trace[-1],flush=True)
    return trace


def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.08)
    assert torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.verify(d.OUT)
    f=d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(d.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(d.OUT/'completed.json'),
                    arms=list(ARMS),steps=d.STEPS,seed=42,microbatch=2),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    train=p[np.random.default_rng(42).permutation(len(p))[:int(.6*len(p))]]
    gal=torch.arange(len(bank['values'])//4)
    gal=gal[~torch.isin(gal,train)]
    old=np.load(d.OUT/'ranks.npz')
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    labels={int(r)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for r,label in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    init=d.init()['direct']
    projection = torch.nn.Conv2d(64, 64, 1, groups=2).cuda()
    heads = torch.nn.ModuleDict({k: ContextHead(init, projection, k) for k in ARMS})
    assert len({sum(p.numel() for p in h.parameters()) for h in heads.values()}) == 1
    def batches(group):
        for p,(imgs,_,meta) in zip(group.tolist(),d.loader(group,ds,labels)):
            sl=slice(4*p,4*p+4)
            torch.testing.assert_close(meta['coordinates'][0],bank['coords'][sl],atol=0,rtol=0)
            values=d.features(imgs[0].cuda(),cap,model,proj)
            with torch.no_grad():
                last,b,z=values
                reference=model.readout((last+b).contiguous())
                torch.testing.assert_close(reference.cpu(),bank['values'][sl],atol=.00003,rtol=.001)
            yield values,reference
    weights=OUT/'heads.pt'
    if not weights.exists():
        rows=[]
        for vs,ref in batches(train):
            if not rows:
                with torch.no_grad():
                    for k,h in heads.items():
                        desc,delta=forward(k,h,model,*vs)
                        assert torch.equal(desc,ref) and torch.equal(delta,vs[1])
            rows.append(tuple(v.cpu() for v in vs))
        trace=fit(heads,model,rows,train,bank)
        assert all(abs(x-s.read(d.OUT/'trace.json')[0][1]['direct'][0])<1e-5 for x in trace[0][1].values())
        s.write(OUT/'trace.json',trace)
        s.readout.atomic_save(weights,heads.state_dict())
        del rows
    heads.load_state_dict(torch.load(weights,weights_only=True))
    heads.eval()
    parts=[]
    with torch.no_grad():
        for i,group in enumerate(gal.split(80)):
            path=OUT/f'shard_{i:02}.pt'
            if not path.exists():
                out={k:[] for k in ARMS}
                error=0.
                for vs,_ in batches(group):
                    for k,h in heads.items():
                        desc,delta=forward(k,h,model,*vs)
                        length=vs[1].norm(dim=1)
                        error=max(error,float(((length-delta.norm(dim=1)).abs()/length.clamp_min(1e-12)).max()))
                        out[k].append(desc.cpu())
                assert error<1e-5
                s.readout.atomic_save(path,dict(desc={k:torch.cat(v) for k,v in out.items()},err=error))
            parts.append(torch.load(path,mmap=True,weights_only=True))
            print('shard',i+1,flush=True)
    cap.close()
    gt=torch.arange(len(gal)).repeat_interleave(3)
    ix=torch.arange(len(gt))
    stats={}
    for k in ('zero','direct',*ARMS):
        if k=='zero':
            v=bank['values'][(4*gal[:,None]+torch.arange(4)).flatten()]
        elif k=='direct':
            v=torch.cat([torch.load(d.OUT/f'shard_{i:02}.pt',weights_only=True,mmap=True)['desc'][k] for i in range(len(parts))])
        else:
            v=torch.cat([part['desc'][k] for part in parts])
        db=v[3::4].cuda()
        q=v.reshape(len(gal),4,-1)[:,:3].reshape(-1,v.shape[1])
        scores=torch.cat([(x.cuda()@db.T).cpu() for x in q.split(64)])
        ranks=d.prev.ranks(scores,gt)
        pos=scores[ix,gt]
        if k in ('zero','direct'):
            assert np.array_equal(old[k],ranks)
        if k=='zero':
            scores[ix,gt]=-torch.inf
            rival=scores.argmax(1)
        stats[k]=(ranks,(pos-scores[ix,rival]).numpy())
    report=dict(parameters=sum(v.numel() for v in heads["axial"].parameters()),budget_error=max(p['err'] for p in parts))
    for split,sel in [('cal',old['cal']),('test',~old['cal'])]:
        out={}
        for k,(rr,margin) in stats.items():
            out[k]=d.prev.metrics(old['zero'][sel],rr[sel])
            out[k]['margin_gain']=float((margin-stats['zero'][1])[sel].mean())
            diff=(stats['direct'][1]-margin)[sel]
            out[k]['plain_minus_arm_margin_ci']=(np.array(d.head.freq.interval(diff))/100).tolist()
            out[k]['plain_minus_arm_R1_ci_pp']=d.head.freq.interval((old['direct'][sel]<=1).astype(float)-(rr[sel]<=1))
        for ref in ('local', 'global'):
            ref_rank, ref_margin = stats[ref]
            rank, margin = stats['axial']
            out['axial_vs_'+ref] = d.prev.metrics(ref_rank[sel],rank[sel])
            out['axial_vs_'+ref]['R1_ci_pp'] = d.head.freq.interval((rank[sel]<=1).astype(float)-(ref_rank[sel]<=1))
            out['axial_vs_'+ref]['margin_diff'] = float((margin-ref_margin)[sel].mean())
        report[split]=out
    s.write(OUT/'summary.json',report)
    np.savez_compressed(OUT/'queries.npz',cal=old['cal'],**{k+'_ranks':v[0] for k,v in stats.items()},**{k+'_margins':v[1] for k,v in stats.items()})
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
