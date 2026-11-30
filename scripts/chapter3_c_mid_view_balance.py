"""Matched depth and initialization controls for the single-encoding retrieval student."""
import copy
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

from scripts import chapter3_c_patch_phase_student as previous
s = graph.shared
OUT = Path('logs/chapter3_c_mid_view_balance_v1')
SEEDS = (42,45,46)
ARMS = tuple(f'{mode}_{seed}' for seed in SEEDS for mode in ('plain','balanced'))


@torch.no_grad()
def encode(images,cap,model,proj):
    last,b,z = d.features(images,cap,model,proj)
    base = model.readout((last+b).contiguous())
    return F.adaptive_avg_pool2d(z[:,96:],(4,4)),base


def train_heads(heads,x,base):
    rng = np.random.default_rng(42)
    opt = torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    labels = torch.arange(len(base),device='cuda')//4
    for step in range(256):
        places = rng.choice(len(base)//4,32,replace=False)
        ix = torch.as_tensor(4*places+rng.integers(4,size=len(places)),device='cuda')
        opt.zero_grad(set_to_none=True)
        for name,h in heads.items():
            desc = F.normalize(base[ix]+h(x[ix]),dim=1)
            scores = desc@base.T/.05
            scores = scores.scatter(1,ix[:,None],-torch.inf)
            positives = labels[ix,None]==labels[None,:]
            loss = (scores.logsumexp(1)-scores.masked_fill(~positives,-torch.inf).logsumexp(1)).mean()
            if name.startswith('balanced'):
                pos_scores = scores.masked_fill(~positives,-torch.inf)
                finite = positives & torch.isfinite(pos_scores)
                pos_mean = pos_scores.masked_fill(~finite,0).sum(1)/finite.sum(1)
                all_views = (scores.logsumexp(1)-pos_mean).mean()
                loss = .5*(loss+all_views)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
        opt.step()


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
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(path),arms=list(ARMS),seed=42,steps=256,seeds=list(SEEDS),source=s.sha(previous.OUT/"completed.json")),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank=torch.load(path,mmap=True,weights_only=True)
    pool=torch.unique(torch.cat(bank['batches'][:64])//4)
    train=pool[np.random.default_rng(42).permutation(len(pool))[:int(.6*len(pool))]]
    args=d.s.rules.settings(True)
    model=d.s.intervention.build(args,torch.device('cuda')).eval().requires_grad_(False)
    cap=d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    gallery=bank['values'][train[:,None]*4+torch.arange(4)].flatten(0,1).cuda()
    heads=torch.nn.ModuleDict()
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=torch.nn.Sequential(torch.nn.Conv2d(192,32,1),torch.nn.GELU(),
            torch.nn.Conv2d(32,32,3,padding=1,groups=32),torch.nn.GELU(),
            torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(32,gallery.shape[1],bias=False)).cuda()
        torch.nn.init.zeros_(net[-1].weight)
        for mode in ('plain','balanced'):
            heads[f'{mode}_{seed}']=copy.deepcopy(net)
    weights=OUT/'heads.pt'
    if not weights.exists():
        xs=[]
        with torch.no_grad():
            for i,(images,_,meta) in enumerate(d.loader(train,ds,labels)):
                place=int(train[i])
                torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],atol=0,rtol=0)
                images=images[0].cuda()
                x,base=encode(images,cap,model,proj)
                torch.testing.assert_close(base,gallery[i*4:i*4+4],rtol=.001,atol=.00003)
                mid=x.chunk(2,dim=1)[1]
                xs.append(torch.cat((mid,mid),1).cpu())
        train_heads(heads,torch.cat(xs).cuda(),gallery)
        s.readout.atomic_save(weights,heads.state_dict())
        print('trained paired mid-layer heads',flush=True)
    heads.load_state_dict(torch.load(weights,weights_only=True))
    heads.eval().requires_grad_(False)
    del bank,gallery
    report=dict(seeds=SEEDS,parameters=sum(p.numel() for p in net.parameters()),datasets={})
    with torch.inference_mode():
        for ds,entry in zip(s.retrieval.benchmark_datasets(322),graph.public_banks()):
            tag,uniform,q,g,truth,archived,_=entry
            folder=Path('logs/chapter3_region_predictor_cuda_v1')/tag
            assert s.read(folder/'contract.json')['benchmark']==s.retrieval.metadata(ds)
            predicted=np.empty_like(uniform)
            assert s.retrieval.load_shards(folder/'predicted',len(ds),predicted)==len(ds)
            deltas={k:[] for k in ARMS}
            for images,ids in DataLoader(Subset(ds,q.tolist()),batch_size=4,num_workers=4):
                x,base=encode(images.cuda(),cap,model,proj)
                torch.testing.assert_close(base.cpu(),torch.from_numpy(uniform[ids.numpy()]),rtol=.001,atol=.00003)
                mid=x.chunk(2,dim=1)[1]
                inputs=torch.cat((mid,mid),1)
                for k,h in heads.items():
                    deltas[k].append(h(inputs).cpu())
            for version,values,archive in [('uniform',uniform,archived),('predicted',predicted,s.read(folder/'predicted.json')['outcomes'])]:
                db=torch.from_numpy(values[g]).cuda()
                hits={}
                for k in ('base',*ARMS):
                    delta=None if k=='base' else torch.cat(deltas[k])
                    records=[]
                    for i in range(0,len(q),48):
                        v=torch.from_numpy(values[q[i:i+48]]).cuda()
                        if delta is not None:
                            v=F.normalize(v+delta[i:i+48].cuda())
                        top=(v@db.T).topk(10).indices.cpu().numpy()
                        records.extend([[np.isin(row[:j],gt).any() for j in (1,10)] for row,gt in zip(top,truth[i:i+len(v)])])
                    hits[k]=np.array(records)
                assert hits['base'][:,0].tolist()==archive
                if version=='uniform':
                    old=np.load(Path('logs/chapter3_c_retrieval_student_controls_v1')/f'{tag}_hits.npz')
                    np.testing.assert_array_equal(hits['plain_42'],old['mid_42'])
                key=tag+'_'+version
                report['datasets'][key]={k:dict(correct=v.sum(0).tolist(),fixed=(v&~hits['base']).sum(0).tolist(),lost=(~v&hits['base']).sum(0).tolist()) for k,v in hits.items()}
                np.savez_compressed(OUT/f'{key}.npz',**hits)
                print(key,report['datasets'][key],flush=True)
                s.write(OUT/'summary.json',report)
                del db
    cap.close()
    s.seal(OUT)
    s.verify(OUT)

if __name__=='__main__':
    main()
