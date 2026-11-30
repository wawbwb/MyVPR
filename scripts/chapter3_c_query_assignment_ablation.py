"""Symmetric A+B+C retrieval ablations on MSLS-val and Pitts30k-val."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_database_graph as graph
from scripts import chapter3_c_depth_residual_factorial as d
from src.models.chapter3_residual_query_assignment import ABWithResidualQueries, native_feature_layout

s = d.s
OUT = Path('logs/chapter3_c_query_assignment_ablation_v1')
ARMS = ('full','softmax','no_bin','feature')


@torch.no_grad()
def frozen(model, images):
    layers = model.select(model.ab,images)
    last = layers[-1]
    _,_,raw = model.ab.neck(layers)
    residual = model.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
    features = (last+residual).contiguous()
    agg = model.ab.visual.aggregator
    x = agg.proj_c(native_feature_layout(features))
    x = agg.norm_input(x.flatten(2).transpose(1,2))
    x,first,_ = agg.boqs[0](x)
    _,second,_ = agg.boqs[1](x)
    return features,residual,first,second


def descriptor(name,head,fc,features,residual,first,second):
    if name != 'base':
        if name in ('full','feature'):
            corr,_ = head(features,features if name=='feature' else residual)
        else:
            logits = head.scores(features).flatten(2)[:,:-1].float()
            if name=='softmax':
                plan = logits.softmax(dim=2)
            else:
                # Same per-query mass of one. Each patch now contributes K/N.
                log_col_mass = float(np.log(logits.shape[1]/logits.shape[2]))
                for _ in range(head.steps):
                    logits = logits-logits.logsumexp(dim=2,keepdim=True)
                    logits = logits-logits.logsumexp(dim=1,keepdim=True)+log_col_mass
                plan = logits.exp()
            pooled = plan @ head.values(residual).flatten(2).transpose(1,2)
            corr = head.expand(pooled)
        second = second+corr
    return F.normalize(fc(torch.cat((first,second),dim=1).transpose(1,2)).flatten(1),dim=1)


def train(model,heads,bank,train_ids,args):
    labels={int(r)//4:l for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for r,l in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    rows=[]
    fc=model.ab.visual.aggregator.fc
    for place,(images,_,meta) in zip(train_ids.tolist(),d.loader(train_ids,ds,labels)):
        sl=slice(4*place,4*place+4)
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][sl],atol=0,rtol=0)
        parts=[frozen(model,chunk.cuda()) for chunk in images[0].split(2)]
        vs=tuple(torch.cat(items) for items in zip(*parts))
        ref=descriptor('base',None,fc,*vs)
        torch.testing.assert_close(ref.cpu(),bank['values'][sl],atol=3e-5,rtol=.001)
        rows.append(tuple(v.cpu() for v in vs))
    rng=np.random.default_rng(42)
    gallery=bank['values'][train_ids[:,None]*4+torch.arange(4)].flatten(0,1).cuda()
    labels=torch.arange(len(gallery),device='cuda')//4
    opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    for step in range(256):
        places=rng.choice(len(train_ids),16,replace=False)
        views=rng.integers(4,size=len(places))
        opt.zero_grad(set_to_none=True)
        losses={name:0. for name in heads}
        for j in range(0,len(places),2):
            pp,vv=places[j:j+2],views[j:j+2]
            vs=[torch.stack([rows[p][k][v] for p,v in zip(pp,vv)]).cuda() for k in range(4)]
            ix=torch.as_tensor(4*pp+vv,device='cuda')
            for name,head in heads.items():
                desc=descriptor(name,head,fc,*vs)
                scores=(desc@gallery.T/.05).scatter(1,ix[:,None],-torch.inf)
                pos=labels[ix,None]==labels[None,:]
                loss=(scores.logsumexp(1)-scores.masked_fill(~pos,-torch.inf).logsumexp(1)).sum()/len(places)
                loss.backward()
                losses[name]+=float(loss.detach())
        for head in heads.values():
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%64==0:
            print('step',step+1,losses,flush=True)


@torch.no_grad()
def evaluate(model,heads,ds):
    tag=ds.dataset_name+'_322'
    ref=graph.PUBLIC/tag
    assert graph.shared.verify(ref)['data']==graph.shared.retrieval.metadata(ds)
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    names=('base',*heads.keys())
    for i,(images,ids) in enumerate(DataLoader(ds,batch_size=4,num_workers=2)):
        path=folder/f'batch_{i:05d}.pt'
        if path.exists():
            continue
        cols={k:[] for k in names}
        for chunk in images.split(2):
            vs=frozen(model,chunk.cuda())
            for name in names:
                cols[name].append(descriptor(name,heads[name] if name!='base' else None,model.ab.visual.aggregator.fc,*vs).cpu())
        s.readout.atomic_save(path,dict(ids=ids,desc={k:torch.cat(v) for k,v in cols.items()}))
        if i%750==0:
            print(tag,'encoded',i*4,len(ds),flush=True)
    hits={}
    for name in names:
        values=torch.empty(len(ds),12288)
        offset=0
        for path in sorted(folder.glob('batch_*.pt')):
            item=torch.load(path,mmap=True,weights_only=True)
            ids=item['ids']
            assert torch.equal(ids,torch.arange(offset,offset+len(ids)))
            values[ids]=item['desc'][name]
            offset+=len(ids)
        assert offset==len(ds)
        qs=values[ds.num_references:].cuda()
        best=qs.new_empty(len(qs),0)
        idx=torch.empty(len(qs),0,dtype=torch.long,device='cuda')
        for j in range(0,ds.num_references,512):
            db=values[j:min(ds.num_references,j+512)].cuda()
            scores,ix=(qs@db.T).topk(min(10,len(db)))
            best,order=torch.cat((best,scores),1).topk(10)
            idx=torch.cat((idx,ix+j),1).gather(1,order)
        hits[name]=np.asarray([[np.isin(r[:k],gt).any() for k in (1,10)] for r,gt in zip(idx.cpu().numpy(),ds.ground_truth)])
        del values,qs
    assert hits['base'][:,0].tolist()==s.read(ref/'boq.json')['outcomes']
    report={}
    for name,h in hits.items():
        report[name]=dict(correct=h.sum(0).tolist(),fixed=(h&~hits['base']).sum(0).tolist(),
                          lost=(~h&hits['base']).sum(0).tolist(),full_fixed=(hits['full']&~h).sum(0).tolist(),
                          full_lost=(~hits['full']&h).sum(0).tolist())
    np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
    print(tag,report,flush=True)
    return report


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2000*1024**2
    torch.cuda.set_per_process_memory_fraction(.07)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42)
    path=d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(d.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),bank=s.sha(path),arms=list(ARMS),steps=256,seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    args=s.rules.settings(True)
    model=ABWithResidualQueries(s.intervention.build(args,torch.device('cuda'))).cuda().eval()
    heads=torch.nn.ModuleDict({k:copy.deepcopy(model.c) for k in ARMS})
    weights=OUT/'heads.pt'
    if not weights.exists():
        bank=torch.load(path,mmap=True,weights_only=True)
        pool=torch.unique(torch.cat(bank['batches'][:64])//4)
        places=pool[np.random.default_rng(42).permutation(len(pool))[:int(.6*len(pool))]]
        train(model,heads,bank,places,args)
        s.readout.atomic_save(weights,heads.state_dict())
        del bank
    heads.load_state_dict(torch.load(weights,weights_only=True))
    results={}
    for ds in graph.shared.retrieval.benchmark_datasets(322):
        results[ds.dataset_name]=evaluate(model,heads,ds)
        s.write(OUT/'summary.json',results)
    s.seal(OUT)
    s.verify(OUT)


if __name__=='__main__':
    main()
