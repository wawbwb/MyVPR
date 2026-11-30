"""Predict a discrete residual strength from one image against a frozen A+B gallery."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts import chapter3_c_depth_residual_factorial as d

s = graph.shared
OUT = Path('logs/chapter3_c_residual_strength_v1')
STRENGTH = (1., .5, 0.)


def encode(images,cap,model,proj):
    last,b,z = d.features(images,cap,model,proj)
    deep,early,mid = z.chunk(3,1)
    cues = []
    for left,right in ((early,mid),(early,deep),(mid,deep)):
        cosine = F.cosine_similarity(left,right,dim=1).flatten(1)
        cues.extend((cosine.mean(1),cosine.std(1)))
    desc = torch.stack([model.readout((last+a*b).contiguous()) for a in STRENGTH],dim=1)
    return torch.stack(cues,1),desc


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    path=d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(d.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(path),strengths=list(STRENGTH),seed=42,ridge=.1),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank=torch.load(path,mmap=True,weights_only=True)
    pool=torch.unique(torch.cat(bank['batches'][:64])//4)
    train=pool[np.random.default_rng(42).permutation(len(pool))[:int(.6*len(pool))]]
    args=d.s.rules.settings(True)
    model=d.s.intervention.build(args,torch.device('cuda')).eval()
    cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    gallery=bank['values'][train[:,None]*4+torch.arange(4)].flatten(0,1).cuda()
    xs,ys=[],[]
    for i,(images,_,meta) in enumerate(d.loader(train,ds,labels)):
        place=int(train[i])
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],atol=0,rtol=0)
        x,desc=encode(images[0].cuda(),cap,model,proj)
        torch.testing.assert_close(desc[:,0],gallery[i*4:i*4+4],rtol=.001,atol=.00003)
        scores=desc @ gallery.T
        pos=scores[:,:,4*i:4*i+4].clone()
        pos[torch.arange(4),:,torch.arange(4)]=-torch.inf
        scores[:,:,4*i:4*i+4]=-torch.inf
        gap=pos.amax(2)-scores.amax(2)
        xs.append(x)
        ys.append(gap-gap[:,0:1])
    x,y=torch.cat(xs),torch.cat(ys)
    mu,sd=x.mean(0),x.std(0).clamp_min(1e-6)
    x=(x-mu)/sd
    bias=y.mean(0)
    weight=torch.linalg.solve(x.T@x/len(x)+.1*torch.eye(x.size(1),device='cuda'),x.T@(y-bias)/len(x))
    del gallery,bank
    report=dict(train_places=len(train),train_mean_gain=bias.tolist(),datasets={})
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
        tag,values,q,g,truth,archived,_=entry
        db=torch.from_numpy(values[g]).cuda()
        pred_ids,choices=[],[]
        for images,ids in DataLoader(Subset(ds,q),batch_size=4,num_workers=2):
            x,desc=encode(images.cuda(),cap,model,proj)
            torch.testing.assert_close(desc[:,0].cpu(),torch.from_numpy(values[ids.numpy()]),rtol=.001,atol=.00003)
            choices.extend((((x-mu)/sd)@weight+bias).argmax(1).tolist())
            pred_ids.extend((desc @ db.T).topk(10).indices.cpu().numpy())
        del db
        pred=np.asarray(pred_ids)
        fixed=np.array([[[np.isin(row[:k],gt).any() for k in (1,10)] for row in rows] for rows,gt in zip(pred,truth)])
        choices=np.array(choices)
        shuffled=np.random.default_rng(42).permutation(choices)
        idx=np.arange(len(q))
        hits=dict(full=fixed[:,0],half=fixed[:,1],off=fixed[:,2],gate=fixed[idx,choices],shuffle=fixed[idx,shuffled],oracle=fixed.any(1))
        assert hits['full'][:,0].tolist()==archived
        rows={k:dict(correct=v.sum(0).tolist(),fixed=(v&~hits['full']).sum(0).tolist(),lost=(~v&hits['full']).sum(0).tolist()) for k,v in hits.items()}
        report['datasets'][tag]=dict(choices=np.bincount(choices,minlength=3).tolist(),hits=rows)
        np.savez_compressed(OUT/f'{tag}_hits.npz',choices=choices,**hits)
        print(tag,report['datasets'][tag],flush=True)
    cap.close()
    s.write(OUT/'summary.json',report)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
