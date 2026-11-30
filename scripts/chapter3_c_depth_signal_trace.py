"""Trace matched cross-depth interventions through the frozen BoQ on preselected places."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d
from src.models.official_boq import native_feature_layout
s=d.s
OUT=Path('logs/chapter3_c_depth_signal_trace_v1')


def stages(boq,last,delta):
    feat=(last+delta).contiguous()
    proj=boq.proj_c(native_feature_layout(feat))
    x=boq.norm_input(proj.flatten(2).transpose(1,2))
    t1,q1,_=boq.boqs[0](x)
    t2,q2,_=boq.boqs[1](t1)
    cat=torch.cat((q1,q2),1)
    read=boq.fc(cat.transpose(1,2)).flatten(1)
    return dict(update=delta,injected=feat,projection=proj,input_norm=x,tokens1=t1,slots1=q1,
                tokens2=t2,slots2=q2,merged=cat,linear=read,descriptor=F.normalize(read))


def summary(x):
    # Bootstrap independent place pairs together (they share the control denominator).
    x=np.array(x).reshape(-1,4)
    ix=np.random.default_rng(817).integers(len(x),size=(3000,len(x)))
    means=x.mean(1)
    return dict(mean=float(means.mean()),median=float(np.median(x)),ci=np.quantile(means[ix].mean(1),[.025,.975]).tolist())


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.085)
    assert torch.cuda.mem_get_info()[0]>2600*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.verify(d.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(d.OUT/'completed.json'),
                    places=128,views=[0,3],seed=817),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json')['residual_vs_direct'])
        return
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    observed=torch.unique(torch.cat(bank['batches'][:64])//4)
    train=observed[np.random.default_rng(42).permutation(len(observed))[:int(.6*len(observed))]]
    allp=torch.arange(len(bank['values'])//4)
    gal=allp[~torch.isin(allp,train)]
    old=np.load(d.head.OUT/'query_ranks.npz')
    cal=gal[old['cal'].reshape(-1,3)[:,0]]
    places=cal[np.random.default_rng(817).permutation(len(cal))[:128]]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    labels={int(r)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for r,label in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    state=torch.load(d.OUT/'heads.pt',weights_only=True)
    heads=d.init().eval()
    heads.load_state_dict(state['state'])
    predictor=state['predictor']
    pairs=[(k,'base') for k in d.ARMS]+[('direct','last'),('residual','last'),('residual','direct')]
    result={}
    small={}
    for group in places.split(2):
        imgs=[]
        for p in group.tolist():
            im,_,meta=ds[labels[p]]
            torch.testing.assert_close(meta['coordinates'],bank['coords'][4*p:4*p+4],rtol=0,atol=0)
            imgs.extend([im[0],im[3]])
        last,b,z=d.features(torch.stack(imgs).cuda(),cap,model,proj)
        states={'base':stages(model.visual.aggregator,last,b)}
        rows=(group[:,None]*4+torch.tensor([0,3])).flatten()
        torch.testing.assert_close(states['base']['descriptor'].cpu(),bank['values'][rows],rtol=.001,atol=.00003)
        for arm,h in heads.items():
            orig,delta=d.forward(arm,h,model,last,b,z,predictor)
            states[arm]=stages(model.visual.aggregator,last,delta)
            torch.testing.assert_close(orig,states[arm]['descriptor'],rtol=.0001,atol=2e-6)
        for a,c in pairs:
            bucket=result.setdefault(a+'_vs_'+c,{})
            for name,tensor in states[c].items():
                v=tensor.flatten(1)
                diff=states[a][name].flatten(1)-v
                base=states['base'][name].flatten(1)
                denom=(base-base.roll(2,0)).norm(dim=1).clamp_min(1e-12)
                observables=dict(relative=diff.norm(dim=1)/v.norm(dim=1).clamp_min(1e-12),
                                 relative_to_places=diff.norm(dim=1)/denom)
                for metric,m in observables.items():
                    bucket.setdefault(name,{}).setdefault(metric,[]).extend(m.cpu().tolist())
        for k in states:
            small.setdefault(k,[]).append(states[k]['descriptor'].cpu())
    cap.close()
    report={arm:{stage:{k:summary(vals) for k,vals in row.items()} for stage,row in stages_.items()} for arm,stages_ in result.items()}
    # Check whether perturbations alter distinctiveness within a fixed 128-place diagnostic gallery.
    sims={}
    for k,v in small.items():
        x=torch.cat(v).cuda()
        sims[k]=x[::2]@x[1::2].T
    neg=sims['base'].clone()
    neg.fill_diagonal_(-torch.inf)
    ix=torch.arange(len(places),device='cuda')
    rival=neg.argmax(1)
    report['descriptor_effect']={}
    for a,c in pairs:
        change=sims[a]-sims[c]
        shift=change.diag()-change[ix,rival]
        report['descriptor_effect'][a+'_vs_'+c]=dict(mean_margin_shift=float(shift.mean()),median_abs_margin_shift=float(shift.abs().median()),positive=int((shift>0).sum()),n=len(shift))
    s.write(OUT/'summary.json',report)
    np.savez_compressed(OUT/'trace.npz',places=places.numpy(),**{a+'_'+stage+'_'+k:np.array(vals) for a,bucket in result.items() for stage,row in bucket.items() for k,vals in row.items()})
    s.seal(OUT)
    s.verify(OUT)
    print('COMPLETE',report['descriptor_effect'])
    for k in report:
        if k!='descriptor_effect':
            print(k,{stage:round(row['relative_to_places']['mean'],6) for stage,row in report[k].items()})


if __name__=='__main__':
    main()
