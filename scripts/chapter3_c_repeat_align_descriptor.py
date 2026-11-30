"""Train a local projection with place retrieval and matched alignment controls."""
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
from scripts import chapter3_c_single_view_repeat_head as previous
prev,s,freq=previous.prev,previous.s,previous.freq
OUT=Path('logs/chapter3_c_repeat_align_descriptor_v1')
ARMS=('retrieval','aligned','shuffled')
BETA=.1


@torch.no_grad()
def extract(groups,ds,labels,bank,cap,heads=None):
    parts=[]
    compact={k:[] for k in ARMS}
    loader=DataLoader(Subset(ds,[labels[int(p)] for p in groups]),batch_size=2,num_workers=2)
    for i,(img,_,meta) in enumerate(loader):
        places=groups[i*2:i*2+len(img)]
        rows=(places[:,None]*4+torch.arange(4)).flatten()
        torch.testing.assert_close(meta['coordinates'].flatten(0,1),bank['coords'][rows],atol=0,rtol=0)
        _,last=cap(img.flatten(0,1).cuda())
        z=freq.regions(last)
        if heads is None:
            parts.append(z.cpu().half())
        else:
            for k in ARMS:
                compact[k].append(pool(heads[k](z)).cpu())
    if heads is None:
        return torch.cat(parts).reshape(len(groups),4,100,-1)
    return {k:torch.cat(v) for k,v in compact.items()}


def pool(tokens):
    return F.normalize(F.normalize(tokens,dim=-1).mean(-2),dim=-1)


def fit(z,base):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    initial=nn.Sequential(nn.Linear(768,128),nn.GELU(),nn.Linear(128,64))
    heads=nn.ModuleDict({k:copy.deepcopy(initial) for k in ARMS}).cuda()
    opt=torch.optim.AdamW(heads.parameters(),lr=.0007)
    b=base.cuda()
    sim=b.mean(1)@b.mean(1).T
    sim.fill_diagonal_(-torch.inf)
    hard=sim.topk(12).indices.cpu().numpy()
    history=[]
    for step in range(450):
        anchors=rng.choice(len(z),12,replace=False)
        ix=np.unique(np.r_[anchors,[rng.choice(hard[i]) for i in anchors]])
        a,p,t=rng.choice(4,3,replace=False).tolist()
        x=z[ix][:,[a,p,t]].cuda().float()
        num=len(x)
        with torch.no_grad():
            # A region must also be a mutual match in a separate same-place view.
            mut=[]
            js=[]
            for view in (1,2):
                corr=x[:,0]@x[:,view].transpose(1,2)
                val,j=corr.max(2)
                ok=(corr.argmax(1).gather(1,j)==torch.arange(100,device='cuda'))&(val>0)
                mut.append(ok)
                js.append(j)
            loc,cell=(mut[0]&mut[1]).nonzero(as_tuple=True)
            dest=js[0][loc,cell]
            control=dest.clone()
            keep=torch.zeros_like(loc,dtype=torch.bool)
            for batch in loc.unique():
                positions=(loc==batch).nonzero().flatten()
                if len(positions)>1:
                    keep[positions]=True
                    control[positions]=dest[positions].roll(int(rng.integers(1,len(positions))))
            loc,cell,dest,control=[v[keep] for v in (loc,cell,dest,control)]
        opt.zero_grad(set_to_none=True)
        last={}
        for k in ARMS:
            mapped=heads[k](x[:,:2])
            global_z=pool(mapped)
            frozen=b[ix,a]@b[ix,p].T
            score=((1-BETA)*frozen+BETA*(global_z[:,0]@global_z[:,1].T))/.05
            ids=torch.arange(num,device='cuda')
            loss=(F.cross_entropy(score,ids)+F.cross_entropy(score.T,ids))*.5
            local_loss=None
            if k!='retrieval' and len(loc):
                unit=F.normalize(mapped,dim=-1)
                logits=(unit[:,0]@unit[:,1].transpose(1,2))/.1
                local_loss=F.cross_entropy(logits[loc,cell],dest if k=='aligned' else control)
                loss=loss+.05*local_loss
            loss.backward()
            last[k]=[float(loss.detach()),None if local_loss is None else float(local_loss.detach())]
        opt.step()
        if step%100==0 or step==449:
            history.append([step,last])
    return heads,history


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.16)
    assert torch.cuda.mem_get_info()[0]>4500*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    bankfile=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(bankfile)==s.read(previous.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(bankfile),steps=450,
                    beta=BETA,local_loss_weight=.05,seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    bank=torch.load(bankfile,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    train=p[:int(.6*len(p))]
    allp=torch.arange(len(bank['values'])//4)
    gallery=allp[~torch.isin(allp,train)]
    old=np.load(previous.OUT/'query_ranks.npz')
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(12,))
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(row)//4:label for batch,ids in zip(schedule,bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=freq.audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    weights=OUT/'heads.pt'
    if not weights.exists():
        z=extract(train,ds,labels,bank,cap)
        heads,history=fit(z,bank['values'][(4*train[:,None]+torch.arange(4))])
        s.write(OUT/'training_trace.json',history)
        s.readout.atomic_save(weights,heads.cpu().state_dict())
        del z
    heads=nn.ModuleDict({k:nn.Sequential(nn.Linear(768,128),nn.GELU(),nn.Linear(128,64)) for k in ARMS}).cuda()
    heads.load_state_dict(torch.load(weights,weights_only=True))
    heads.eval()
    print('training complete',flush=True)
    parts=[]
    for i,group in enumerate(gallery.split(80)):
        cache=OUT/f'shard_{i:02}.pt'
        if not cache.exists():
            s.readout.atomic_save(cache,extract(group,ds,labels,bank,cap,heads))
        parts.append(torch.load(cache,weights_only=True))
        print('shard',i+1,flush=True)
    cap.close()
    base=bank['values'][(4*gallery[:,None]+torch.arange(4)).flatten()]
    truth=torch.arange(len(gallery)).repeat_interleave(3)
    ranks={}
    for k in ('base',*ARMS):
        desc=base if k=='base' else torch.cat((base*(1-BETA)**.5,torch.cat([row[k] for row in parts])*BETA**.5),dim=1)
        db=desc[3::4].cuda()
        q=desc.reshape(len(gallery),4,-1)[:,:3].reshape(-1,desc.shape[1])
        ranks[k]=np.concatenate([prev.ranks(x.cuda()@db.T,tar) for x,tar in zip(q.split(64),truth.split(64))])
        del db
    assert np.array_equal(old['base'],ranks['base'])
    report={}
    for name,sel in [('cal',old['cal']),('test',~old['cal'])]:
        out={k:prev.metrics(ranks['base'][sel],v[sel]) for k,v in ranks.items()}
        for comp in ('base','retrieval','shuffled'):
            out['aligned_vs_'+comp+'_ci_pp']={str(t):freq.interval((ranks['aligned'][sel]<=t).astype(float)-(ranks[comp][sel]<=t)) for t in (1,10)}
        report[name]=out
    s.write(OUT/'comparison.json',report)
    np.savez_compressed(OUT/'ranks.npz',cal=old['cal'],**ranks)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
