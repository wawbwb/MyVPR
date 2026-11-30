"""Mine real C-induced first-rank failures in geographically filtered GSV galleries."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_query_region_public as public
from scripts import chapter3_c_post_b_rank_trace as legacy_split
from src.slgd_hard_protocol import distance_metres

c,s,region=public.c,public.s,public.region
d=c.d
OUT=Path('logs/chapter3_c_dense_flip_mining_v1')
SEEDS=(42,43,44)


def images(places):
    return (places[:,None]*4+np.arange(4)).ravel()


def positive_indices(positions):
    return positions[:,None]//4*4+(positions[:,None]%4+np.arange(1,4))%4


def negatives(base, coords, anchors):
    candidates=[]
    for ix in np.array_split(anchors,max(1,(len(anchors)+63)//64)):
        valid=distance_metres(coords[ix],coords)>=25
        valid &= ix[:,None]//4!=np.arange(len(base))[None,:]//4
        assert valid.any(1).all()
        scores=base[ix]@base.T
        masked=scores.masked_fill(~torch.from_numpy(valid).cuda(),-torch.inf)
        value,index=masked.max(1)
        candidates.append((index.cpu().numpy(),value.cpu().numpy()))
    return tuple(np.concatenate(parts) for parts in zip(*candidates))


def choose(bank, places, count, random_count, seed):
    rows=images(places)
    z=bank['values'][rows].cuda()
    coords=bank['coords'][rows].numpy()
    anchors=np.arange(len(z))
    negative,nscore=negatives(z,coords,anchors)
    ps=(z[:,None]*z[positive_indices(anchors)]).sum(2).cpu().numpy()
    margin=ps-nscore[:,None]
    # Use only already-correct proxy pairs when ranking a place's fragility.
    fragility=np.where(margin>0,margin,np.inf).reshape(len(places),-1).min(1)
    best=np.argsort(fragility,kind='stable')[:count]
    assert np.isfinite(fragility[best]).all()
    rest=np.setdiff1d(np.arange(len(places)),best)
    random=np.random.default_rng(seed).choice(rest,random_count,replace=False)
    chosen=np.r_[best,random]
    gallery=np.unique(np.r_[chosen,negative[images(chosen)]//4])
    return places[chosen],places[gallery],fragility[chosen]


def gallery_rows(model,predictor,heads,dataset,labels,bank,places):
    out={k:[] for k in ('base',*heads)}
    for i,(place,(frames,_,meta)) in enumerate(zip(places,d.loader(torch.from_numpy(places),dataset,labels))):
        place=int(place)
        ix=list(range(4*place,4*place+4))
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][ix],rtol=0,atol=0)
        feat=c.prior.extract(model,predictor,frames[0],ix)
        out['base'].append(model.readout(feat).cpu())
        for name,z in public.read_many(model.visual.aggregator,feat,heads).items():
            out[name].append(z.cpu())
        if (i+1)%200==0:
            print('encoded',i+1,'/',len(places),flush=True)
    return {k:torch.cat(z) for k,z in out.items()}


def assess(banks, gallery, chosen, coords, hard_count):
    index={place:i for i,place in enumerate(gallery.tolist())}
    anchors=images(np.asarray([index[place] for place in chosen.tolist()]))
    refs=positive_indices(anchors)
    positions=[]
    report={}
    events={}
    for name,z in banks.items():
        bank=z.cuda()
        wrong,ns=negatives(bank,coords,anchors)
        scores=(bank[anchors,None]*bank[refs]).sum(2).cpu().numpy()
        margin=scores-ns[:,None]
        positions.append((name,wrong,margin))
        del bank
    _,orig_neg,orig=positions[0]
    for name,neg,margin in positions:
        failure=(orig>0)&(margin<=0)
        rescues=(orig<=0)&(margin>0)
        row,view=np.nonzero(failure)
        events[name]=np.column_stack((images(gallery)[anchors[row]],
                                     images(gallery)[refs[row,view]],images(gallery)[neg[row]]))
        report[name]={}
        for cohort,sl in [('hard',slice(None,4*hard_count)),('random',slice(4*hard_count,None))]:
            first=orig[sl]
            report[name][cohort]=dict(queries=len(first),trials=first.size,base_correct=int((first>0).sum()),
                flipped=int(failure[sl].sum()),rescued=int(rescues[sl].sum()),
                best_view_flipped=int(((first.max(1)>0)&(margin[sl].max(1)<=0)).sum()),
                changed_impostor=int((orig_neg[sl]!=neg[sl]).sum()))
    return report,events


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>5000*1024**2
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    data=torch.load(c.prior.prior.m.OUT/'train.pt',weights_only=True)
    with np.load(legacy_split.OUT/'fresh.npz') as previous:
        excluded=np.r_[data['places'].numpy(),previous['places']]
    args=s.rules.settings(True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ix in zip(schedule,bank['batches']) for r,l in zip(ix[::4],batch)}
    pool=np.setdiff1d(np.array(sorted(labels)),excluded)
    shuffled=np.random.default_rng(773).permutation(pool)
    split=int(.7*len(pool))
    dataset=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    predictor=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    state=torch.load(c.OUT/'weights.pt',weights_only=True,map_location='cpu')
    heads={}
    for seed in SEEDS:
        name=f'shared_{seed}'
        heads[name]=c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
        heads[name].load_state_dict(state[name])
    summary={}
    for name,places,hard,random in [('train',shuffled[:split],350,120),('held',shuffled[split:],140,60)]:
        chosen,gallery,proxy=choose(bank,places,hard,random,776)
        print(name,'candidate pool',len(places),'enriched gallery',len(gallery),flush=True)
        path=OUT/f'{name}_bank.pt'
        if not path.exists():
            encoded=gallery_rows(model,predictor,heads,dataset,labels,bank,gallery)
            s.readout.atomic_save(path,dict(gallery=torch.from_numpy(gallery),banks=encoded))
        saved=torch.load(path,weights_only=True,mmap=True)
        np.testing.assert_array_equal(gallery,saved['gallery'].numpy())
        report,events=assess(saved['banks'],gallery,chosen,bank['coords'][images(gallery)].numpy(),hard)
        summary[name]=dict(pool=len(places),gallery_places=len(gallery),cohorts=report,
                           proxy_median=[float(np.median(proxy[:hard])),float(np.median(proxy[hard:]))],
                           distinct_flip_pairs=len(np.unique(np.concatenate(list(events.values()))[:,:2],axis=0)))
        np.savez_compressed(OUT/f'{name}_events.npz',gallery=gallery,anchors=chosen,**events)
        s.write(OUT/'summary.json',summary)
        print(name,summary[name],flush=True)


if __name__=='__main__':
    main()
