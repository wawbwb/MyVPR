"""Matched clean retrieval and appearance-consistency calibration on frozen A1+B."""

import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

from scripts import chapter3_c_spatial_relation as previous
from scripts import chapter3_c_appearance_screen as screen
from scripts.train_hcen_vpr import tensor_hash
from src.models.chapter3_appearance_calibration import AppearanceCalibration

shared=previous.shared
OUT=Path('logs/chapter3_c_appearance_calibration_v1')
ARMS=('boq','retrieval','consistent','shuffled')
BATCHES,STEPS,AUGMENTED_VIEWS=64,256,8
CAP=.00625


def heads_for(device):
    torch.manual_seed(shared.readout.SEED)
    head=AppearanceCalibration(cap=CAP).to(device)
    heads={a:copy.deepcopy(head) for a in ARMS[1:]}
    heads['shuffled'].shuffled=True
    return heads


@torch.inference_mode()
def augmented_cache(model,data,indices,schedule):
    folder=OUT/'training_cache'
    folder.mkdir(exist_ok=True)
    loader=DataLoader(shared.PlaceBatches(data,indices,schedule),batch_size=None,num_workers=4)
    paths=[]
    for i,(images,labels,coords) in enumerate(loader):
        path,marker=folder/f'{i:04d}.pt',folder/f'{i:04d}.json'
        source=previous.OUT/'training_cache'/f'{i:04d}.pt'
        if shared.sha(source)!=shared.read(source.with_suffix('.json'))['sha256']:
            raise ValueError('Clean A1+B training cache changed')
        paths.append((source,path))
        if marker.exists():
            if shared.sha(path)!=shared.read(marker)['sha256']:
                raise ValueError('Augmented training cache changed')
            continue
        clean=torch.load(source,map_location='cpu',weights_only=True)
        if not torch.equal(clean['labels'],labels) or not torch.equal(clean['coords'],coords):
            raise ValueError('Photometric batch identity differs from the frozen source')
        condition=screen.CONDITIONS[1:][i%4]
        image=screen.perturb(images[:AUGMENTED_VIEWS].cuda(),condition)
        features=torch.cat([previous.enhanced(model,x).cpu() for x in image.split(4)])
        shared.readout.atomic_save(path,dict(features=features,labels=labels[:AUGMENTED_VIEWS],
            coords=coords[:AUGMENTED_VIEWS],condition=condition))
        shared.write(marker,dict(sha256=shared.sha(path)))
        shared.write(OUT/'progress.json',dict(phase='augmentation_cache',batches=i+1,total=len(schedule)))
        if (i+1)%8==0:
            print('CACHE',i+1,len(schedule),flush=True)
    return paths


def fit(model,heads,paths):
    final=OUT/'readout.pt'
    if final.exists():
        if shared.sha(final)!=shared.read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Calibration weights changed')
        weights=torch.load(final,map_location='cpu',weights_only=True)
        for arm,head in heads.items():
            head.load_state_dict(weights[arm])
        return
    optimizers={a:torch.optim.AdamW(h.parameters(),lr=1e-4,weight_decay=0.) for a,h in heads.items()}
    trace={a:[] for a in heads}
    checkpoint=OUT/'checkpoint.pt'
    start=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['contract']!=shared.sha(OUT/'contract.json'):
            raise ValueError('Training state identity changed')
        start,trace=saved['step'],saved['trace']
        for a,h in heads.items():
            h.load_state_dict(saved['models'][a])
            optimizers[a].load_state_dict(saved['optimizers'][a])
    lossfn=shared.VPRLossFunction()
    for step in range(start,STEPS):
        source,augmented=paths[step%BATCHES]
        clean=torch.load(source,map_location='cpu',weights_only=True)
        aug=torch.load(augmented,map_location='cpu',weights_only=True)
        features=clean['features'].cuda()
        changed=aug['features'].cuda()
        teacher=clean['base'].cuda()
        for arm,head in heads.items():
            optimizer=optimizers[arm]
            optimizer.zero_grad(set_to_none=True)
            desc,norm=previous.descriptors(model,head,features)
            perturbed,_=previous.descriptors(model,head,changed)
            if step==0:
                torch.testing.assert_close(desc,teacher,rtol=1e-5,atol=1e-6)
                if bool(norm.any()):
                    raise ValueError('Zero calibration altered A1+B')
            ms=shared.gps_filtered_retrieval(lossfn,desc,clean['labels'].cuda(),clean['coords'].numpy())
            aug_ms=shared.gps_filtered_retrieval(lossfn,perturbed,aug['labels'].cuda(),aug['coords'].numpy())
            preserve=(desc-teacher).square().sum(dim=1).mean()
            consistency=(perturbed-teacher[:len(perturbed)]).square().sum(dim=1).mean()
            loss=.75*ms+.25*aug_ms+.1*preserve
            if arm!='retrieval':
                loss=loss+consistency
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite appearance calibration loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            trace[arm].append(dict(retrieval=float(ms.detach()),augmented_retrieval=float(aug_ms.detach()),
                preserve=float(preserve.detach()),consistency=float(consistency.detach()),
                feature_update=float(norm.detach().mean())))
        if (step+1)%16==0:
            shared.readout.atomic_save(checkpoint,dict(step=step+1,trace=trace,
                contract=shared.sha(OUT/'contract.json'),models={a:h.state_dict() for a,h in heads.items()},
                optimizers={a:o.state_dict() for a,o in optimizers.items()}))
            shared.write(OUT/'progress.json',dict(phase='training',steps=step+1,total=STEPS))
            print('TRAIN',step+1,STEPS,flush=True)
    tmp=final.with_suffix('.pt.tmp')
    torch.save({a:h.state_dict() for a,h in heads.items()},tmp)
    shared.write(OUT/'training_summary.json',dict(trace=trace,checkpoint_sha256=shared.sha(tmp)))
    tmp.replace(final)


def comparisons(rows):
    return dict(counts={a:sum(r['outcomes']) for a,r in rows.items()},
        recall={a:r['recall'] for a,r in rows.items()},
        consistent_vs={a:shared.exact_paired(rows[a]['outcomes'],rows['consistent']['outcomes'])
                       for a in ('boq','retrieval','shuffled')})


@torch.inference_mode()
def stress_msls(model,heads,dataset,args):
    tag='msls-val_322'
    folder=OUT/'msls_appearance'
    folder.mkdir(exist_ok=True)
    bank={}
    for arm in ARMS:
        features=np.empty((len(dataset),12288),np.float32)
        if shared.retrieval.load_shards(OUT/tag/arm,len(dataset),features)!=len(dataset):
            raise ValueError('Clean evaluation cache incomplete')
        bank[arm]=torch.from_numpy(features[:dataset.num_references]).cuda()
    loader=DataLoader(Subset(dataset,range(dataset.num_references,len(dataset))),batch_size=12,
                      num_workers=args.workers)
    result={}
    for condition in ('color','combined'):
        descriptor={a:[] for a in ARMS}
        for batch,(images,ids) in enumerate(loader):
            shared.write(OUT/'progress.json',dict(phase='appearance_evaluation',
                condition=condition,queries=min((batch+1)*12,len(dataset.ground_truth)),total=len(dataset.ground_truth)))
            output,_=previous.describe(model,None,heads,screen.perturb(images,condition))
            for arm,values in zip(ARMS,output):
                descriptor[arm].append(values)
        metrics={}
        for arm in ARMS:
            query=torch.from_numpy(np.concatenate(descriptor[arm])).cuda()
            pred=np.concatenate([(q@bank[arm].T).topk(20,dim=1).indices.cpu().numpy() for q in query.split(64)])
            hits=np.asarray([[np.isin(row[:k],gt).any() for k in (1,5,10,20)]
                             for row,gt in zip(pred,dataset.ground_truth)])
            metrics[arm]=dict(outcomes=hits[:,0].tolist(),recall=hits.mean(0).tolist())
        result[condition]=comparisons(metrics)
        shared.write(folder/f'{condition}.json',metrics)
        print('STRESS',condition,result[condition]['counts'],flush=True)
    shared.write(folder/'comparison.json',result)
    return result


def evaluate(model,heads,args):
    reader=shared.readout
    reader.OUT,reader.ARMS=OUT,ARMS
    reader.describe,reader.pair_results=previous.describe,comparisons
    for head in heads.values():
        head.eval()
    datasets=shared.retrieval.benchmark_datasets(322)
    clean={f'{ds.dataset_name}_322':reader.public_benchmark(model,None,heads,ds,322,args.workers)
           for ds in datasets}
    stress=stress_msls(model,heads,datasets[0],args)
    subset=shared.audit_query_subset()
    outcomes={a:shared.read(OUT/'pitts30k-val_322'/f'{a}.json')['outcomes'] for a in ARMS}
    short={a:[values[i] for i in subset] for a,values in outcomes.items()}
    shared.write(OUT/'comparison.json',dict(clean=clean,msls_appearance=stress,
        yaw_subset=dict(counts={a:sum(v) for a,v in short.items()},
            consistent_vs={a:shared.exact_paired(short[a],short['consistent']) for a in ('boq','retrieval','shuffled')}),
        exploratory=True))


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free<12288 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected established GPU with 12 GiB free, actual {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.4,0)
        args=shared.rules.settings(True)
        data,cache,source=shared.rules.context(args)
        schedule=source['config']['schedule'][:BATCHES]
        if schedule!=shared.read(previous.OUT/'contract.json')['schedule']:
            raise ValueError('Frozen clean training schedule changed')
        heads=heads_for('cuda')
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),
            model_code=shared.code_hash(ROOT/'src/models/chapter3_appearance_calibration.py'),
            clean_cache=shared.sha(previous.OUT/'completed.json'),schedule=schedule,
            perturbation_code=shared.code_hash(Path(screen.__file__)),
            arms=list(ARMS),cap=CAP,steps=STEPS,augmented_views=AUGMENTED_VIEWS,
            preserve_weight=.1,consistency_weight=1.,
            parameters={a:sum(p.numel() for p in h.parameters()) for a,h in heads.items()},
            seed=shared.readout.SEED),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        model=shared.intervention.build(args,torch.device('cuda'))
        baseline_hash=tensor_hash(model)
        print('GPU ready',free,'MiB; appearance calibration arms',ARMS,flush=True)
        paths=augmented_cache(model,data,cache['train_indices'],schedule)
        fit(model,heads,paths)
        if tensor_hash(model)!=baseline_hash or any(p.grad is not None for p in model.parameters()):
            raise ValueError('Frozen A1+B changed')
        evaluate(model,heads,args)
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
