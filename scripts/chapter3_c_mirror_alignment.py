"""Frozen symmetry probe with output pooling and aligned/unaligned feature controls."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_single_view_repeat_head as head
prev,s,freq=head.prev,head.s,head.freq
OUT=Path('logs/chapter3_c_mirror_alignment_v1')
ARMS=('mirror','output_mean','aligned','unaligned')


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    assert torch.cuda.mem_get_info()[0]>4200*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    f=prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(head.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(f),arms=list(ARMS),
                    seed=42,weights=[.5,.5]),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    train=p[:int(.6*len(p))]
    allp=torch.arange(len(bank['values'])//4)
    gal=allp[~torch.isin(allp,train)]
    old=np.load(head.OUT/'query_ranks.npz')
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(12,))
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(row)//4:label for batch,ids in zip(schedule,bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=freq.audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    def neck(img):
        _,x=cap(img)
        _,_,r=model.neck((x,x,x))
        return x+s.budget.allocate(x*(1-4e-6),r,torch.ones_like(r[:,0]))
    chunks=[]
    for i,group in enumerate(gal.split(80)):
        cache=OUT/f'shard_{i:02}.pt'
        if not cache.exists():
            part={k:[] for k in ARMS}
            loader=DataLoader(Subset(ds,[labels[int(p)] for p in group]),batch_size=1,num_workers=2)
            for place,(imgs,_,meta) in zip(group.tolist(),loader):
                rows=slice(4*place,4*place+4)
                torch.testing.assert_close(meta['coordinates'][0],bank['coords'][rows],atol=0,rtol=0)
                img=imgs[0].cuda()
                x=neck(img)
                rev=neck(img.flip([-1]))
                base=model.readout(x.contiguous())
                torch.testing.assert_close(base.cpu(),bank['values'][rows],rtol=.001,atol=.00003)
                other=model.readout(rev.contiguous())
                part['mirror'].append(other.cpu())
                part['output_mean'].append(F.normalize(base+other).cpu())
                for k,v in [('aligned',rev.flip([-1])),('unaligned',rev)]:
                    part[k].append(model.readout(((x+v)*.5).contiguous()).cpu())
            s.readout.atomic_save(cache,{k:torch.cat(v) for k,v in part.items()})
        chunks.append(torch.load(cache,weights_only=True,mmap=True))
        print('shard',i+1,flush=True)
    cap.close()
    gt=torch.arange(len(gal)).repeat_interleave(3)
    base=bank['values'][(gal[:,None]*4+torch.arange(4)).flatten()]
    ranks={}
    for k in ('base',*ARMS):
        v=base if k=='base' else torch.cat([part[k] for part in chunks])
        q=v.reshape(len(gal),4,-1)[:,:3].reshape(-1,v.shape[1])
        db=v[3::4].cuda()
        ranks[k]=np.concatenate([prev.ranks(x.cuda()@db.T,t) for x,t in zip(q.split(64),gt.split(64))])
        if k=='mirror':
            similarity=(base*v).sum(1).numpy()
            original=base[3::4].cuda()
            ranks['mirror_query_only']=np.concatenate([prev.ranks(x.cuda()@original.T,t) for x,t in zip(q.split(64),gt.split(64))])
    assert np.array_equal(ranks['base'],old['base'])
    report={}
    for key,sel in [('cal',old['cal']),('test',~old['cal'])]:
        out={k:prev.metrics(ranks['base'][sel],r[sel]) for k,r in ranks.items()}
        for arm,ctrl in [('aligned','base'),('aligned','unaligned'),('aligned','output_mean'),('output_mean','base')]:
            out[arm+'_vs_'+ctrl+'_ci_pp']={str(t):freq.interval((ranks[arm][sel]<=t).astype(float)-(ranks[ctrl][sel]<=t)) for t in (1,10)}
        out['median_original_mirror_cos']=float(np.median(similarity.reshape(-1,4)[:,:3].flatten()[sel]))
        report[key]=out
    s.write(OUT/'comparison.json',report)
    np.savez_compressed(OUT/'ranks.npz',cal=old['cal'],**ranks)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__=='__main__':
    main()
