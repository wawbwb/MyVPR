"""Audit true dual-positive rank flips with disjoint query and gallery images."""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_flip_replay as replay
from src.slgd_hard_protocol import distance_metres

c,s,region,d,mining=replay.c,replay.s,replay.region,replay.d,replay.mining
OUT=Path('logs/chapter3_c_fixed_gallery_flip_v1')
PARTITIONS=tuple(itertools.combinations(range(4),2))


def score_banks(gallery,chosen,coordinates,banks):
    lookup={place:i for i,place in enumerate(gallery.tolist())}
    anchor_places=np.asarray([lookup[int(p)] for p in chosen])
    query_ids,labels,positives=[],[],[]
    result={key:[] for key in banks}
    for partition,views in enumerate(PARTITIONS):
        q_views=np.setdiff1d(np.arange(4),views)
        q=(anchor_places[:,None]*4+q_views).ravel()
        g=(np.arange(len(gallery))[:,None]*4+views).ravel()
        p=q[:,None]//4*4+views
        query_ids.append(q)
        positives.append(p)
        labels.append(np.full(len(q),partition))
        ref={name:z[g].cuda() for name,z in banks.items()}
        query={name:z[q].cuda() for name,z in banks.items()}
        positive={name:z[p].cuda() for name,z in banks.items()}
        for start in range(0,len(q),64):
            sl=slice(start,start+64)
            valid=distance_metres(coordinates[q[sl]],coordinates[g])>=25
            valid &= q[sl,None]//4!=g[None,:]//4
            assert valid.any(1).all()
            allowed=torch.from_numpy(valid).cuda()
            for name in banks:
                paired=(query[name][sl,None]*positive[name][sl]).sum(-1)
                best_pos=paired.max(1).values
                score=(query[name][sl]@ref[name].T).masked_fill(~allowed,-torch.inf)
                best_neg,neg_idx=score.max(1)
                rank=1+(score>=best_pos[:,None]).sum(1)
                result[name].append(np.column_stack((rank.cpu().numpy(),
                    (best_pos-best_neg).cpu().numpy(),g[neg_idx.cpu().numpy()])))
        del ref,query,positive
    info=dict(query=np.concatenate(query_ids),positive=np.concatenate(positives),partition=np.concatenate(labels))
    return info,{name:np.concatenate(v) for name,v in result.items()}


def summarize(info,metrics,hard_count,gallery,chosen):
    hard_ids=set(chosen[:hard_count].tolist())
    hard=np.asarray([gallery[q//4] in hard_ids for q in info['query']])
    baseline=metrics['base'][:,0]==1
    stats={}
    for key,z in metrics.items():
        hit=z[:,0]==1
        stats[key]={}
        for group,use in [('hard',hard),('random',~hard)]:
            lost=use&baseline&~hit
            fixed=use&~baseline&hit
            stats[key][group]=dict(trials=int(use.sum()),base_correct=int((baseline&use).sum()),
                r1=int((hit&use).sum()),r10=int(((z[:,0]<=10)&use).sum()),
                lost=int(lost.sum()),fixed=int(fixed.sum()),rank2_fixed=int((fixed&(metrics['base'][:,0]==2)).sum()),
                distinct_query_lost=len(np.unique(info['query'][lost])),
                distinct_query_fixed=len(np.unique(info['query'][fixed])))
    return stats


def calibrated_banks(g,bank):
    args=s.rules.settings(True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ix in zip(schedule,bank['batches']) for r,l in zip(ix[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    predictor=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    weights=torch.load(replay.OUT/'weights.pt',weights_only=True,map_location='cpu')
    heads={}
    for name,state in weights.items():
        heads[name]=c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
        heads[name].load_state_dict(state)
    return mining.gallery_rows(model,predictor,heads,ds,labels,bank,g)


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>5000*1024**2
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    report={}
    for split,hard in [('train',350),('held',140)]:
        cache=torch.load(mining.OUT/f'{split}_bank.pt',weights_only=True,mmap=True)
        g=cache['gallery'].numpy()
        with np.load(mining.OUT/f'{split}_events.npz') as events:
            chosen=events['anchors']
            np.testing.assert_array_equal(g,events['gallery'])
        banks=dict(cache['banks'])
        if split=='held':
            calibrated=calibrated_banks(g,bank)
            torch.testing.assert_close(calibrated.pop('base'),banks['base'],rtol=.001,atol=3e-5)
            banks.update(calibrated)
        coords=bank['coords'][mining.images(g)].numpy()
        info,metrics=score_banks(g,chosen,coords,banks)
        report[split]=summarize(info,metrics,hard,g,chosen)
        ids=mining.images(g)
        np.savez_compressed(OUT/f'{split}.npz',query=ids[info['query']],positive=ids[info['positive']],
                            partition=info['partition'],gallery=g,**metrics)
        s.write(OUT/'summary.json',report)
        print(split,{name:{group:[v['fixed'],v['lost'],v['rank2_fixed']] for group,v in values.items()}
                     for name,values in report[split].items()},flush=True)


if __name__=='__main__':
    main()
