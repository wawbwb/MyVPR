"""Frozen full-gallery intermediate retrieval with calibration-only score fusion."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.chapter3_c_masked_ranking import prior,s
from scripts.slgd_mid_screen import dataset
from scripts.train_slgd import MatchedPlaces
from src.slgd_layer_protocol import LayerCapture

SOURCE = Path('logs/chapter3_c_intermediate_recall_v1')
OUT = Path('logs/chapter3_c_intermediate_recall_gpu_v1')
LAYERS = (8,10,11,12)
WEIGHTS = (.1,.25,.5)


def extract(bank,gallery,model,args):
    cache = s.read(args.cache/'contract.json')
    schedule = s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels = {}
    for batch, rows in zip(schedule,bank['batches']):
        for place,label in zip((rows[::4]//4).tolist(),batch):
            assert labels.setdefault(place,label)==label
    data = dataset(args)
    ids = cache['train_indices']
    assert [str(data.places_ids[i]) for i in ids]==cache['train_places']
    ds = MatchedPlaces(data,ids,99)
    cap = LayerCapture(model.visual.backbone,LAYERS)
    result = {}
    agg = model.visual.aggregator
    for shard,group in enumerate(gallery.split(80)):
        path = OUT/f'features_{shard:02}.pt'
        if shard < 3:
            path = SOURCE/path.name
            assert path.is_file()
        if not path.exists():
            block = {}
            loader = DataLoader(Subset(ds,[labels[int(i)] for i in group]),batch_size=2,num_workers=2)
            for j,(images,_,meta) in enumerate(loader):
                rows=(group[2*j:2*j+len(images),None]*4+torch.arange(4)).flatten()
                torch.testing.assert_close(meta['coordinates'].flatten(0,1),bank['coords'][rows],rtol=0,atol=0)
                for offset,image in enumerate(images.flatten(0,1).split(1)):
                    layers,last = cap(image.cuda())
                    for k,v in layers.items():
                        block.setdefault(str(k),[]).append(F.normalize(v.mean((2,3)),dim=1).cpu())
                    _,_,res = model.neck((last,last,last))
                    enhanced = last+s.budget.allocate(last*(1-4e-6),res,torch.ones_like(res[:,0]))
                    x=agg.proj_c(s.context.native_feature_layout(enhanced.contiguous()))
                    x=agg.norm_input(x.flatten(2).transpose(1,2))
                    x,a,_=agg.boqs[0](x)
                    _,b,_=agg.boqs[1](x)
                    combined=agg.fc(torch.cat((a,b),1).transpose(1,2)).flatten(1)
                    torch.testing.assert_close(F.normalize(combined,dim=1).cpu(),bank['values'][rows[offset:offset+1]],rtol=.001,atol=.00003)
                    first=F.linear(a.transpose(1,2),agg.fc.weight[:,:a.shape[1]]).flatten(1)
                    block.setdefault('boq1',[]).append(F.normalize(first,dim=1).cpu())
            s.readout.atomic_save(path,{k:torch.cat(v) for k,v in block.items()})
        values=torch.load(path,mmap=True,weights_only=True)
        assert set(values)=={'8','10','11','12','boq1'}
        assert all(len(v)==4*len(group) and torch.isfinite(v).all() for v in values.values())
        for k,v in values.items():
            result.setdefault(k,[]).append(v)
        print('shard',shard+1,'of',len(gallery.split(80)),flush=True)
    cap.close()
    return {k:torch.cat(v) for k,v in result.items()}


def ranks(sim,truth):
    result=[]
    for block,target in zip(sim.split(128),truth.split(128)):
        block=block.cuda()
        pos=block.gather(1,target.cuda()[:,None])
        result.append((1+(block>pos).sum(1)).cpu())
    return torch.cat(result).numpy()


def metrics(base,rr):
    return {str(k):dict(correct=int((rr<=k).sum()),fixed=int(((base>k)&(rr<=k)).sum()),
                        lost=int(((base<=k)&(rr>k)).sum())) for k in (1,10)}


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.055)
    free,_ = torch.cuda.mem_get_info()
    if free < 1900*1024**2:
        raise RuntimeError(f'Insufficient free GPU memory: {free//1024**2} MiB')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    f=prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(f.with_suffix('.json'))['sha256']
    old=s.read(SOURCE/'contract.json')
    assert old==dict(code=s.code_hash(Path(__file__).with_name('chapter3_c_intermediate_recall.py')),bank=s.sha(f),layers=list(LAYERS),weights=list(WEIGHTS),seed=42)
    inherited=[s.sha(SOURCE/f'features_{i:02}.pt') for i in range(3)]
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),preexisting=inherited,bank=s.sha(f),layers=list(LAYERS),
                    weights=list(WEIGHTS),seed=42),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    tr,hold=p.tensor_split([int(.6*len(p))])
    allp=torch.arange(len(bank['values'])//4)
    gallery=allp[~torch.isin(allp,tr)]
    extra=allp[~torch.isin(allp,p)]
    cal=torch.cat((hold,extra[np.random.default_rng(3107).choice(len(extra),len(hold),replace=False)]))
    test=gallery[~torch.isin(gallery,cal)]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    values=extract(bank,gallery,model,args)
    del model
    torch.cuda.empty_cache()
    values['base']=bank['values'][(gallery[:,None]*4+torch.arange(4)).flatten()]
    scores={}
    for k,v in values.items():
        db=v[3::4].cuda()
        q=v.reshape(len(gallery),4,-1)[:,:3].reshape(-1,v.shape[-1])
        scores[k]=torch.cat([(part.cuda()@db.T).cpu() for part in q.split(64)])
        del db
    names=['base']+[k for k in scores if k!='base']
    summary={}
    stored={}
    for name,places in [('cal',cal),('test',test)]:
        truth=torch.searchsorted(gallery,places.sort().values).repeat_interleave(3)
        idx=truth*3+torch.arange(3).repeat(len(places))
        base=scores['base'][idx]
        rr0=ranks(base,truth)
        res={'base':metrics(rr0,rr0)}
        candidates={'base':rr0}
        for k in names[1:]:
            other=scores[k][idx]
            res[k]=metrics(rr0,ranks(other,truth))
            for w in WEIGHTS:
                key=f'{k}@{w}'
                candidates[key]=ranks((1-w)*base+w*other,truth)
        if name=='cal':
            selected=max(candidates,key=lambda k:((candidates[k]<=10).sum(),(candidates[k]<=1).sum()))
        rr=candidates[selected]
        res['selected']=metrics(rr0,rr)
        summary[name]=res
        stored[name+'_base']=rr0
        stored[name+'_selected']=rr
        for k in (1,10):
            diff=((rr<=k).astype(float)-(rr0<=k)).reshape(-1,3).mean(1)
            boots=np.random.default_rng(42).integers(len(diff),size=(3000,len(diff)))
            res['selected'][str(k)]['ci_pp']=(100*np.quantile(diff[boots].mean(1),[.025,.975])).tolist()
    summary['rule']=selected
    np.savez(OUT/'ranks.npz',**stored)
    s.write(OUT/'comparison.json',summary)
    s.seal(OUT)
    s.verify(OUT)
    print(summary,flush=True)


if __name__=='__main__':
    main()
