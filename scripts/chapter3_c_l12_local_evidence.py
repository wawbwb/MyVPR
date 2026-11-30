"""Frozen L12 mutual-region and spatial-consensus audit on the locked fusion rule."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_intermediate_recall_gpu as prev
from scripts.train_slgd import MatchedPlaces

s=prev.s
OUT=Path('logs/chapter3_c_l12_local_evidence_v1')
CUT=[float(x) for x in (2,.1,.05,.02,0)]


def pair(q,r,perms):
    sim=q@r.T
    v,j=sim.max(1)
    i=torch.arange(len(q),device=q.device)
    mutual=sim.argmax(0)[j]==i
    i,j,v=i[mutual],j[mutual],v[mutual].clamp_min(0)
    # Strongest common displacement, allowing a one-cell error on either axis.
    jj=perms[:,j]
    dx=jj%10-i%10
    dy=jj//10-i//10
    support=((dx[:,:,None]-dx[:,None,:]).abs()<=1)&((dy[:,:,None]-dy[:,None,:]).abs()<=1)
    score=(support*v).sum(-1).amax(1)/100
    quadrants=(i//50)*2+(i%10)//5
    return score.cpu().numpy(),[len(i),len(quadrants.unique()),float(v.mean())]


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.055)
    assert torch.cuda.mem_get_info()[0]>1900*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    old=prev.OUT
    s.verify(old)
    assert s.read(old/'comparison.json')['rule']=='12@0.1'
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(old/'completed.json'),cuts=CUT),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    path=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(old/'contract.json')['bank']
    bank=torch.load(path,weights_only=True,mmap=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    tr,hold=p.tensor_split([int(.6*len(p))])
    allp=torch.arange(len(bank['values'])//4)
    gallery=allp[~torch.isin(allp,tr)]
    extra=allp[~torch.isin(allp,p)]
    cal=torch.cat((hold,extra[np.random.default_rng(3107).choice(len(extra),len(hold),replace=False)]))
    feats=torch.cat([torch.load((prev.SOURCE if i<3 else old)/f'features_{i:02}.pt',weights_only=True,mmap=True)['12'] for i in range(35)])
    rr=np.load(old/'ranks.npz')
    rows=(gallery[:,None]*4+torch.arange(4)).flatten()
    scores=[]
    for data in (bank['values'][rows],feats):
        db=data[3::4].cuda()
        query=data.reshape(len(gallery),4,-1)[:,:3].reshape(-1,data.shape[1])
        scores.append(torch.cat([(x.cuda()@db.T).cpu() for x in query.split(64)]))
        del db
    base=scores[0]
    fusion=.9*base+.1*scores[1]
    truth=torch.arange(len(gallery)).repeat_interleave(3)
    qry=(gallery[:,None]*4+torch.arange(3)).flatten()
    mask=torch.isin(qry//4,cal).numpy()
    rb,rf=prev.ranks(base,truth),prev.ranks(fusion,truth)
    for name,subset in [('cal',mask),('test',~mask)]:
        assert np.array_equal(rb[subset],rr[name+'_base']) and np.array_equal(rf[subset],rr[name+'_selected'])
    ba,fu=base.argmax(1),fusion.argmax(1)
    base.scatter_(1,truth[:,None],-torch.inf)
    neg=base.argmax(1)
    pairs=set()
    disagree=(ba!=fu).numpy()
    audit=(rb>1)|(rf>1)
    ref=gallery*4+3
    for i in np.flatnonzero(disagree|audit):
        for c in (truth[i],neg[i],ba[i],fu[i]):
            pairs.add((int(qry[i]),int(ref[c])))
    needed={v for item in pairs for v in item}
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    capture=prev.LayerCapture(model.visual.backbone,(12,))
    cache=s.read(args.cache/'contract.json')
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(row)//4:label for batch,ids in zip(schedule,bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=MatchedPlaces(prev.dataset(args),cache['train_indices'],99)
    patch={}
    for place in sorted({r//4 for r in needed}):
        images,_,meta=ds[labels[place]]
        for v,image in enumerate(images):
            r=place*4+v
            if r not in needed:
                continue
            torch.testing.assert_close(meta['coordinates'][v],bank['coords'][r],rtol=0,atol=0)
            _,x=capture(image[None].cuda())
            index=int(torch.searchsorted(gallery,place))*4+v
            torch.testing.assert_close(F.normalize(x.mean((2,3))).cpu()[0],feats[index],rtol=.001,atol=.00003)
            patch[r]=F.normalize(F.adaptive_avg_pool2d(x,(10,10)).flatten(2)[0].T,dim=1).cpu()
    capture.close()
    values={}
    for q,r in sorted(pairs):
        rng=np.random.default_rng(81000+q)
        perms=torch.tensor(np.stack([np.arange(100)]+[rng.permutation(100) for _ in range(16)]),device='cuda')
        values[q,r]=pair(patch[q].cuda(),patch[r].cuda(),perms)
    delta=np.zeros((len(qry),17))
    diagnostic=np.zeros((len(qry),4))
    for i in np.flatnonzero(disagree|audit):
        def get(c):
            return values[int(qry[i]),int(ref[c])]
        delta[i]=get(fu[i])[0]-get(ba[i])[0]
        pos,pm=get(truth[i])
        hard,hm=get(neg[i])
        diagnostic[i]=[pos[0]-hard[0],*np.subtract(pm,hm)]
    out={}
    for k in (1,10):
        table={}
        for name,subset in [('cal',mask),('test',~mask)]:
            table[name]={}
            for group,sel in [('fixed',(rb>k)&(rf<=k)),('lost',(rb<=k)&(rf>k)),('both_missed',(rb>k)&(rf>k))]:
                x=diagnostic[subset&sel]
                table[name][group]=dict(n=len(x),means=x.mean(0).tolist() if len(x) else [],positive_wins=int((x[:,0]>0).sum()))
        out['audit'+str(k)]=table
    def gated(cut):
        return np.where(disagree[:,None]&(delta>cut),rf[:,None],rb[:,None])
    correct=[int((gated(c)[mask,0]<=1).sum()) for c in CUT]
    chosen=CUT[int(np.argmax(correct))]
    active=CUT[1+int(np.argmax(correct[1:]))]
    for label,c in [('locked',chosen),('best_active',active)]:
        ranks=gated(c)[~mask]
        out[label]=dict(cut=c,metrics=prev.metrics(rb[~mask],ranks[:,0]),switches=int((disagree[~mask]&(delta[~mask,0]>c)).sum()),shuffle_r1=(ranks==1).sum(0)[1:].tolist())
    out.update(cal_correct=correct,pairs=len(pairs),images=len(needed),disagreements=[int(disagree[mask].sum()),int(disagree[~mask].sum())])
    np.savez_compressed(OUT/'queries.npz',q=qry.numpy(),cal=mask,base=rb,fused=rf,delta=delta,diagnostic=diagnostic,disagree=disagree)
    s.write(OUT/'comparison.json',out)
    s.seal(OUT)
    s.verify(OUT)
    print(out,flush=True)


if __name__=='__main__':
    main()
