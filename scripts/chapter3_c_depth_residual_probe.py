"""Label-free depth reconstruction within development places. No retrieval output selects the design."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_single_view_repeat_head as head
s,prev=head.s,head.prev
OUT=Path('logs/chapter3_c_depth_residual_probe_v1')


def collect(places,ds,labels,bank,cap,matrix):
    store=[]
    for p in places.tolist():
        im,_,meta=ds[labels[p]]
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*p],atol=0,rtol=0)
        maps,_=cap(im[:1].cuda())
        projected=[]
        for k in (12,8,10):
            z=maps[k].permute(0,2,3,1)
            projected.append((F.layer_norm(z,(768,))@matrix).squeeze(0))
        x,y,z=projected
        # Remove the outside ring so all four neighbours exist.
        center=x[1:-1,1:-1]
        neigh=(x[:-2,1:-1]+x[2:,1:-1]+x[1:-1,:-2]+x[1:-1,2:])*.25
        store.append(torch.cat((center,neigh,y[1:-1,1:-1],z[1:-1,1:-1]),-1).cpu())
    return torch.stack(store).cuda()


def fit(x,y,test):
    x=x.flatten(0,-2)
    y=y.flatten(0,-2)
    xm,ym=x.mean(0),y.mean(0)
    x=x-xm
    gram=x.T@x
    penalty=.001*gram.diag().mean()*torch.eye(len(gram),device=x.device)
    beta=torch.linalg.solve(gram+penalty,x.T@(y-ym))
    return (test-xm)@beta+ym


def summarize(vec):
    a=vec.cpu().numpy()
    boots=np.random.default_rng(73).integers(len(a),size=(3000,len(a)))
    return [float(a.mean()),*np.quantile(a[boots].mean(1),[.025,.975]).tolist()]


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.08)
    assert torch.cuda.mem_get_info()[0]>2300*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    f=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(head.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(f),layers=[8,10,12],
        seed=2381,train=192,test=128,width=96,ridge=.001),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    dev=p[np.random.default_rng(42).permutation(len(p))[:int(.6*len(p))]]
    ids=dev[np.random.default_rng(2381).permutation(len(dev))[:320]]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(8,10,12))
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:label for batch,rows in zip(schedule,bank['batches']) for r,label in zip(rows[::4],batch)}
    ds=head.freq.audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    matrix=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    data=collect(ids,ds,labels,bank,cap,matrix)
    cap.close()
    x,n,y8,y10=data.split(96,-1)
    # Shuffle at fitting and evaluation using independent within-image permutations.
    gen=torch.Generator().manual_seed(1823)
    perm=torch.rand(len(data),n.shape[1]*n.shape[2],generator=gen).argsort(1).cuda()
    def shuffle(v):
        return v.flatten(1,2).gather(1,perm[:,:,None].expand(-1,-1,96)).reshape_as(v)
    out={}
    for k,y in [('8',y8),('10',y10)]:
        yt=y[192:]
        norm=(yt-y[:192].mean((0,1,2))).square().mean((1,2,3))
        def predict(features):
            return fit(features[:192],y[:192],features[192:])
        c=predict(x)
        actual=predict(torch.cat((x,n),-1))
        null=predict(torch.cat((x,shuffle(n)),-1))
        def r2(v):
            return 1-(yt-v).square().mean((1,2,3))/norm
        res=yt-actual
        res=res-res.mean((1,2),keepdim=True)
        def adj(v):
            return .5*(F.cosine_similarity(v[:,1:],v[:,:-1],dim=-1).mean((1,2))+F.cosine_similarity(v[:,:,1:],v[:,:,:-1],dim=-1).mean((1,2)))
        rp=res.flatten(1,2).gather(1,perm[192:,:,None].expand(-1,-1,96)).reshape_as(res)
        out[k]={label:summarize(v) for label,v in [('center_r2',r2(c)),('neighbor_r2',r2(actual)),
                ('shuffled_neighbor_r2',r2(null)),('neighbor_minus_shuffled',r2(actual)-r2(null)),
                ('residual_adjacent_cos',adj(res)),('shuffled_residual_adjacent_cos',adj(rp)),
                ('residual_adjacent_gain',adj(res)-adj(rp))]}
    s.write(OUT/'summary.json',out)
    s.seal(OUT)
    s.verify(OUT)
    print(out,flush=True)


if __name__=='__main__':
    main()
