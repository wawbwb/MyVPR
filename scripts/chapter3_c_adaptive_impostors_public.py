"""Compare frozen mining strategies against the complete benchmark galleries."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_query_region_endpoints as endpoints
from scripts import chapter3_c_adaptive_impostors as training

s,region,c=endpoints.s,endpoints.region,endpoints.c
OUT=Path('logs/chapter3_c_adaptive_impostors_public_v1')


def benchmark(test,msls):
    if test:
        from scripts import chapter3_c_protected_metric_test as transfer
        from scripts.chapter3_c_mid_test_transfer import PittsburghDataset, replication
        ds=PittsburghDataset(Path('datasets/pitts30k-test'),replication.old.res.input_transform(322))
        base=torch.load(transfer.OUT/'regional_base.pt',weights_only=True,mmap=True).numpy()
        g=np.arange(ds.num_references)
        q=np.arange(len(g),len(ds))
        with np.load(transfer.OUT/'hits.npz') as old:
            yield ds,'pitts30k-test_322',base,q,g,ds.ground_truth,old['base'],None,None,{}
        return
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),endpoints.public.profile.m.graph.public_banks()):
        tag,uniform,q,g,truth,_,_=entry
        if tag.startswith('msls-val' if msls else 'pitts30k-val'):
            base=np.empty_like(uniform)
            assert s.retrieval.load_shards(region.OUT/tag/'predicted',len(ds),base)==len(ds)
            del uniform
            if msls:
                reference=endpoints.public.metric.OUT/f'{tag}_hits.npz'
                with np.load(reference) as old:
                    yield ds,tag,base,q,g,truth,old['base'],None,None,{}
                return
            with np.load(endpoints.OUT/'hits.npz') as old:
                yield ds,tag,base,q,g,truth,old['base'],old['focus'],old['baseline_rank2'],{
                    f'previous_{seed}':old[f'both_{seed}'] for seed in training.SEEDS}


def find_rank2(base,q,g,truth):
    db=torch.from_numpy(base[g]).cuda()
    ranks=[]
    for start in range(0,len(q),48):
        ids=q[start:start+48]
        top=(torch.from_numpy(base[ids]).cuda()@db.T).topk(2).indices.cpu().numpy()
        ranks.extend(p[0] not in t and p[1] in t for p,t in zip(top,truth[start:start+len(ids)]))
    return np.asarray(ranks)


def compact_ranking(gallery,queries,k):
    q=torch.from_numpy(queries).cuda()
    scores=q.new_full((len(q),k),-torch.inf)
    indices=torch.zeros((len(q),k),device=q.device,dtype=torch.long)
    for offset in range(0,len(gallery),512):
        refs=torch.from_numpy(gallery[offset:offset+512]).cuda()
        values,local=(q@refs.T).topk(k)
        scores,pos=torch.cat((scores,values),dim=1).topk(k)
        indices=torch.cat((indices,local+offset),dim=1).gather(1,pos)
    return indices.cpu().numpy()


def compact_evaluate(gallery,queries,truth):
    top=compact_ranking(gallery,queries,10)
    hits=np.asarray([[np.isin(row[:k],labels).any() for k in (1,10)] for row,labels in zip(top,truth)])
    return top[:,0],hits


@torch.inference_mode()
def main():
    global OUT
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    compact='--compact' in sys.argv[1:]
    assert torch.cuda.mem_get_info()[0]>(2200 if compact else 4200)*1024**2
    torch.cuda.set_per_process_memory_fraction(.06 if compact else .16)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    source = training.OUT
    test='--pitts-test' in sys.argv[1:]
    msls='--msls' in sys.argv[1:]
    assert not (test and msls)
    if '--dual-reference' in sys.argv[1:]:
        from scripts import chapter3_c_dual_reference_training as dual
        source = dual.OUT
        OUT = Path('logs/chapter3_c_dual_reference_test_v1' if test else 'logs/chapter3_c_dual_reference_public_v1')
    if '--online-protection' in sys.argv[1:]:
        from scripts import chapter3_c_online_rank_protection as online
        source = online.OUT
        OUT = Path('logs/chapter3_c_online_rank_protection_test_v1' if test else
                   'logs/chapter3_c_online_rank_protection_public_v1')
    if '--scale-robust' in sys.argv[1:]:
        from scripts import chapter3_c_scale_robust_training as robust
        source = robust.OUT
        OUT = Path('logs/chapter3_c_scale_robust_test_v1' if test else 'logs/chapter3_c_scale_robust_public_v1')
    if '--correctness-distillation' in sys.argv[1:]:
        from scripts import chapter3_c_correctness_distillation as distill
        source = distill.OUT
        OUT = Path('logs/chapter3_c_correctness_distillation_test_v1' if test else
                   'logs/chapter3_c_correctness_distillation_public_v1')
    if msls:
        OUT = OUT.with_name(OUT.name.replace('_public_v1','_msls_v1'))
    OUT.mkdir(exist_ok=True)
    weights=torch.load(source/'weights.pt',weights_only=True,map_location='cpu')
    if '--clean-only' in sys.argv[1:]:
        weights={name:state for name,state in weights.items() if name.startswith('clean_')}
        assert len(weights)==3
    evaluate=compact_evaluate if compact else endpoints.evaluate
    for ds,tag,base,q,g,truth,archived,focus,rank2,old_hits in benchmark(test,msls):
        _,baseline=evaluate(base[g],base[q],truth)
        np.testing.assert_array_equal(baseline,archived)
        if rank2 is None:
            if compact:
                order=compact_ranking(base[g],base[q],2)
                rank2=np.asarray([row[0] not in t and row[1] in t for row,t in zip(order,truth)])
            else:
                rank2=find_rank2(base,q,g,truth)
        if focus is None:
            focus=np.empty(0,dtype=np.int64)
        paths={name:OUT/f'{name}.npy' for name in weights}
        if not all(path.exists() for path in paths.values()):
            model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
            predictor=region.predictor.load_head().cuda().eval()
            agg=model.visual.aggregator
            heads={}
            for key,state in weights.items():
                heads[key]=c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
                heads[key].load_state_dict(state)
            pending={name:OUT/f'{name}.partial.npy' for name in heads}
            output={name:np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=base.shape)
                    for name,path in pending.items()}
            batch_size=2 if compact else 4
            for step,(images,ids) in enumerate(DataLoader(ds,batch_size=batch_size,num_workers=4)):
                row=ids.numpy()
                feat=c.prior.extract(model,predictor,images,ids.tolist())
                values=endpoints.public.read_many(agg,feat,heads)
                if step%(2000//batch_size)==0:
                    np.testing.assert_allclose(model.readout(feat).cpu().numpy(),base[row],rtol=.001,atol=3e-5)
                    print(tag,'encoded',int(ids[-1])+1,'/',len(ds),flush=True)
                for key,value in values.items():
                    output[key][row]=value.cpu().numpy()
            for array in output.values():
                array.flush()
            del array,output,model,agg,heads,predictor
            torch.cuda.empty_cache()
            for name,path in pending.items():
                path.replace(paths[name])
        results={'base':baseline,**old_hits}
        for name,path in paths.items():
            value=np.load(path,mmap_mode='r')
            _,results[name]=evaluate(value[g],value[q],truth)
        report={k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                       lost=(~v&baseline).sum(0).tolist(),rank2_fixed=int((v[:,0]&rank2).sum()),
                       previous_common_losses=int((~v[focus,0]).sum())) for k,v in results.items()}
        np.savez_compressed(OUT/'hits.npz',**results,focus=focus,baseline_rank2=rank2)
        s.write(OUT/'summary.json',report)
        print(report,flush=True)


if __name__=='__main__':
    main()
