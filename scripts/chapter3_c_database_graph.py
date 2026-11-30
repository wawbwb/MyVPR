"""Equal-displacement database graph aggregation on frozen A1+B descriptors."""

import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from scripts import chapter3_overlap_readout as shared
from src.slgd_hard_protocol import distance_metres

OUT=Path('logs/chapter3_c_database_graph_v2')
PUBLIC=Path('logs/chapter3_c_spatial_relation_v1')
GSV=Path('logs/chapter3_c_reliability_v1')
NEIGHBORS,TEMPERATURE=5,.07
LENGTHS=(.02,.05,.10)
ARMS=('ordinary','reciprocal','shuffled')
SEED=42


@torch.inference_mode()
def graph(database,folder):
    path=folder/'graph.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            ids,scores=z['ids'],z['scores']
        if ids.shape!=(len(database),NEIGHBORS):
            raise ValueError('Graph shape differs from frozen database')
        return ids,scores
    ids,scores=[],[]
    for start in range(0,len(database),128):
        part=database[start:start+128]@database.T
        part[torch.arange(len(part),device='cuda'),torch.arange(start,start+len(part),device='cuda')]=-torch.inf
        values,indices=part.topk(NEIGHBORS,dim=1)
        scores.append(values.cpu().numpy())
        ids.append(indices.cpu().numpy())
        if start%2048==0:
            shared.write(OUT/'progress.json',dict(phase='database_graph',database=folder.name,
                references=start+len(part),total=len(database)))
    ids,scores=np.concatenate(ids),np.concatenate(scores)
    if not np.isfinite(scores).all() or (ids==np.arange(len(database))[:,None]).any():
        raise ValueError('Invalid visual-only reference graph')
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,ids=ids,scores=scores)
    temporary.replace(path)
    return ids,scores


@torch.inference_mode()
def directions(database,ids,scores):
    mutual=(ids[ids]==np.arange(len(ids))[:,None,None]).any(axis=2)
    eligible=mutual.any(axis=1)
    rng=np.random.default_rng(SEED)
    donors=rng.permutation(len(database))
    while ((donors[ids]==np.arange(len(ids))[:,None]) & mutual).any():
        donors=rng.permutation(len(database))
    result={a:np.empty((len(database),12288),np.float32) for a in ARMS}
    valid={a:np.zeros(len(database),bool) for a in ARMS}
    for arm in ARMS:
        for start in range(0,len(database),128):
            end=min(start+128,len(database))
            selected=ids[start:end]
            support=np.ones_like(selected,dtype=bool) if arm=='ordinary' else mutual[start:end]
            if arm=='shuffled':
                selected=donors[selected]
            active=torch.from_numpy(support).cuda()
            logits=torch.from_numpy(scores[start:end]).cuda()/TEMPERATURE
            logits=logits.masked_fill(~active,-torch.inf)
            # Rows with no reciprocal edges stay inactive for all three arms.
            logits=torch.where(active.any(dim=1,keepdim=True),logits,torch.zeros_like(logits))
            weights=logits.softmax(dim=1)
            neighbors=database[torch.from_numpy(selected).cuda()]
            aggregate=(weights[:,:,None]*neighbors).sum(dim=1)
            original=database[start:end]
            tangent=aggregate-original*((aggregate*original).sum(dim=1,keepdim=True)/
                                         original.square().sum(dim=1,keepdim=True))
            # Close reference views can leave a small parallel component after
            # cancellation. Reproject before normalizing the update direction.
            tangent=tangent-original*((tangent*original).sum(dim=1,keepdim=True)/
                                       original.square().sum(dim=1,keepdim=True))
            norm=tangent.norm(dim=1)
            valid[arm][start:end]=(norm>1e-5).cpu().numpy()
            result[arm][start:end]=F.normalize(tangent,dim=1).cpu().numpy()
    common=eligible
    for mask in valid.values():
        common=common&mask
    return result,common,dict(reciprocal_nodes=int(eligible.sum()),updated_nodes=int(common.sum()),
        references=len(database),mean_reciprocal_degree=float(mutual.sum(1).mean()))


@torch.inference_mode()
def retrieve(queries,database,gt,qcoords=None,gcoords=None):
    predictions=[]
    for start in range(0,len(queries),64):
        scores=queries[start:start+64]@database.T
        if qcoords is not None:
            allowed=distance_metres(qcoords[start:start+len(scores)],gcoords)>=25.
            for i,positive in enumerate(gt[start:start+len(scores)]):
                allowed[i,positive]=True
            scores.masked_fill_(~torch.from_numpy(allowed).cuda(),-torch.inf)
        predictions.extend(scores.topk(20,dim=1).indices.cpu().tolist())
    predictions=np.asarray(predictions)
    hits=np.asarray([[np.isin(row[:k],positives).any() for k in (1,5,10,20)]
                     for row,positives in zip(predictions,gt)])
    return dict(correct=int(hits[:,0].sum()),queries=len(hits),outcomes=hits[:,0].tolist(),
                recall=hits.mean(0).tolist(),predictions=predictions.tolist())


@torch.inference_mode()
def evaluate(tag,values,q,g,gt,archived,coords=None):
    folder=OUT/tag
    shared.open_contract(folder,dict(parent=shared.sha(OUT/'contract.json'),
                                    images=len(values),references=len(g),queries=len(q)),True)
    if (folder/'completed.json').exists():
        shared.verify(folder)
        return shared.read(folder/'comparison.json')
    database=torch.from_numpy(values[g]).cuda()
    queries=torch.from_numpy(values[q]).cuda()
    qc,gc=(None,None) if coords is None else (coords[q],coords[g])
    baseline=retrieve(queries,database,gt,qc,gc)
    if baseline['outcomes']!=archived:
        raise ValueError('Original A1+B outcomes differ from archived results')
    shared.write(folder/'boq.json',baseline)
    ids,scores=graph(database,folder)
    deltas,common,integrity=directions(database,ids,scores)
    output=torch.empty_like(database)
    mask=torch.from_numpy(common).cuda()[:,None]
    results={}
    for length in LENGTHS:
        rows={}
        cosine=1-length**2/2
        sine=math.sqrt(1-cosine**2)
        for arm in ARMS:
            path=folder/f'{arm}_{length:g}.json'
            if path.exists():
                rows[arm]=shared.read(path)
                continue
            direction=torch.from_numpy(deltas[arm]).cuda()
            error=torch.zeros((),device=database.device)
            for x,t,m,y in zip(database.split(256),direction.split(256),mask.split(256),output.split(256)):
                y.copy_(torch.where(m,F.normalize(cosine*x+sine*t,dim=1),x))
                active=m[:,0]
                if bool(active.any()):
                    block_error=((y[active]-x[active]).norm(dim=1)-length).abs().max()
                    error=torch.maximum(error,block_error)
            if float(error)>2e-6:
                raise ValueError(f'Database perturbation mismatch: {error}')
            del direction
            rows[arm]=retrieve(queries,output,gt,qc,gc)
            shared.write(path,rows[arm])
            shared.write(OUT/'progress.json',dict(phase='retrieval',dataset=tag,arm=arm,length=length))
            print('EVAL',tag,length,arm,rows[arm]['correct'],flush=True)
        results[f'{length:g}']=dict(counts={a:r['correct'] for a,r in rows.items()},
            reciprocal_vs={a:shared.exact_paired(r['outcomes'],rows['reciprocal']['outcomes'])
                           for a,r in dict(boq=baseline,ordinary=rows['ordinary'],shuffled=rows['shuffled']).items()})
    summary=dict(queries=len(q),baseline=baseline['correct'],graph=integrity,levels=results)
    shared.write(folder/'comparison.json',summary)
    shared.seal(folder)
    return summary


def public_banks():
    for ds in shared.retrieval.benchmark_datasets(322):
        tag=f'{ds.dataset_name}_322'
        folder=PUBLIC/tag
        if shared.verify(folder)['data']!=shared.retrieval.metadata(ds):
            raise ValueError('Public database identity changed')
        values=np.empty((len(ds),12288),np.float32)
        if shared.retrieval.load_shards(folder/'boq',len(ds),values)!=len(ds):
            raise ValueError('Incomplete A1+B descriptors')
        q,g=np.arange(ds.num_references,len(ds)),np.arange(ds.num_references)
        archived=shared.read(folder/'boq.json')['outcomes']
        yield tag,values,q,g,ds.ground_truth,archived,None


def gsv_bank():
    plan=shared.read(GSV/'contract.json')['plan']
    values=np.empty((plan['rows'],12288),np.float32)
    coords=np.empty((plan['rows'],2),np.float64)
    seen=np.zeros(len(values),bool)
    for f in sorted((GSV/'gsv_cache').glob('*.pt')):
        row=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
        ids=row['indices'].numpy()
        if seen[ids].any():
            raise ValueError('Duplicate GSV rows')
        values[ids],coords[ids]=row['base'].numpy(),row['coords'].numpy()
        seen[ids]=True
    if not seen.all():
        raise ValueError('GSV descriptor cache incomplete')
    q,g=[np.asarray(plan[k]) for k in ('query_rows','gallery_rows')]
    positive=np.asarray(plan['positive_gallery_indices'])
    with np.load(GSV.with_name('chapter3_c_reliability_inputs_v1.npz'),allow_pickle=False) as z:
        archived=(z['candidates'][:,0]==positive).tolist()
    return 'gsv_development',values,q,g,[[int(p)] for p in positive],archived,coords


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free<4096 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected established GPU with 4 GiB free, actual {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.16,0)
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),neighbors=NEIGHBORS,
            temperature=TEMPERATURE,lengths=list(LENGTHS),arms=list(ARMS),
            public_source=shared.sha(PUBLIC/'completed.json'),gsv_source=shared.sha(GSV/'completed.json'),
            seed=SEED,scope='Exposed development data; fixed reference-only graph, equal angular updates'),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        print('GPU ready',free,'MiB; database-only graph with equal descriptor displacement',flush=True)
        results={}
        for inputs in public_banks():
            results[inputs[0]]=evaluate(*inputs)
        inputs=gsv_bank()
        results[inputs[0]]=evaluate(*inputs)
        subset=shared.audit_query_subset()
        folder=OUT/'pitts30k-val_322'
        original=shared.read(folder/'boq.json')['outcomes']
        subgroup={}
        for length in LENGTHS:
            rows={arm:shared.read(folder/f'{arm}_{length:g}.json')['outcomes'] for arm in ARMS}
            short={a:[v[i] for i in subset] for a,v in dict(boq=original,**rows).items()}
            subgroup[f'{length:g}']=dict(counts={a:sum(v) for a,v in short.items()},
                reciprocal_vs={a:shared.exact_paired(short[a],short['reciprocal'])
                               for a in ('boq','ordinary','shuffled')})
        shared.write(OUT/'comparison.json',dict(metrics=results,yaw_subset=subgroup,exploratory=True))
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
