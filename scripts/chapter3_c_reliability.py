"""Fit local-evidence switch reliability on disjoint GSV place partitions."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scripts import chapter3_c_local_rerank as local
from scripts import chapter3_c_rerank_coverage as coverage
from src.slgd_hard_protocol import distance_metres

shared = local.shared
OUT = Path('logs/chapter3_c_reliability_v1')
SEED, EPOCHS = 119, 128
FEATURES = ('global_difference', 'appearance_difference', 'geometry_difference',
            'global_top1_gap', 'candidate_rank', 'global_candidate',
            'appearance_candidate', 'geometry_candidate', 'appearance_top1',
            'geometry_top1', 'appearance_spread', 'geometry_spread')


@torch.inference_mode()
def encode(model, data, plan):
    folder = OUT/'gsv_cache'
    folder.mkdir(exist_ok=True)
    rows = plan['rows']
    base = np.empty((rows, 12288), np.float32)
    coordinates = np.empty((rows, 2), np.float64)
    loader = DataLoader(shared.readout.PlannedPlaces(data, plan), batch_size=16,
                        num_workers=4, collate_fn=shared.readout.collate)
    count = 0
    for batch, (images, indices, coords) in enumerate(loader):
        start, end = count, count+len(images)
        if indices.tolist() != list(range(start, end)):
            raise ValueError('GSV image order changed')
        path = folder/f'{batch:05d}.pt'
        marker = folder/f'{batch:05d}.json'
        if marker.exists():
            if shared.sha(path) != shared.read(marker)['sha256']:
                raise ValueError('GSV feature shard changed')
            entry = torch.load(path, map_location='cpu', weights_only=True)
        else:
            descriptors, tokens = [], []
            for part in images.split(4):
                resized = F.interpolate(part.cuda(), (322,322), mode='bicubic',
                                        align_corners=False, antialias=True)
                layers = shared.selected_features(model, resized)
                last = layers[-1]
                _, _, residual = model.neck(layers)
                residual = shared.budget.allocate(last*(1-4e-6), residual,
                                                  torch.ones_like(residual[:,0]))
                descriptors.append(model.readout((last+residual).contiguous()).cpu())
                tokens.append(F.normalize(last.flatten(2).transpose(1,2), dim=-1).half().cpu())
            entry = dict(indices=indices, coords=coords, base=torch.cat(descriptors),
                         tokens=torch.cat(tokens))
            shared.readout.atomic_save(path, entry)
            shared.write(marker, dict(sha256=shared.sha(path)))
        if not torch.equal(entry['indices'], indices) or not torch.equal(entry['coords'], coords):
            raise ValueError('GSV cached sample identities changed')
        base[start:end] = entry['base'].numpy()
        coordinates[start:end] = coords.numpy()
        count = end
        shared.write(OUT/'progress.json', dict(phase='gsv_encoding', images=end, total=rows))
        if (batch+1)%16 == 0 or end == rows:
            print('GSV ENCODE', end, rows, flush=True)
    if count != rows:
        raise ValueError('Incomplete GSV population')
    return base, coordinates


def mine(base, coordinates, plan):
    q, g, positive = [np.asarray(plan[k]) for k in
                       ('query_rows','gallery_rows','positive_gallery_indices')]
    bank = torch.from_numpy(base[g]).cuda()
    candidates, values = [], []
    for start in range(0,len(q),64):
        sl = slice(start,start+64)
        similarity = torch.from_numpy(base[q[sl]]).cuda() @ bank.T
        allowed = distance_metres(coordinates[q[sl]], coordinates[g]) >= 25.
        allowed[np.arange(len(q[sl])),positive[sl]] = True
        similarity.masked_fill_(~torch.from_numpy(allowed).cuda(), -torch.inf)
        scores, ids = similarity.topk(5,dim=1)
        candidates.append(ids.cpu().numpy())
        values.append(scores.cpu().numpy())
    return np.concatenate(candidates), np.concatenate(values)


@torch.inference_mode()
def score_gsv(candidates, plan):
    path = OUT/'gsv_scores.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z['candidates'],candidates):
                raise ValueError('GSV candidates changed')
            return np.stack((z['appearance'],z['geometry']))
    shape = (plan['rows'],23**2,768)
    token_file = OUT/'gsv_tokens.npy'
    tokens = np.lib.format.open_memmap(token_file, mode='w+',dtype=np.float16,shape=shape)
    for shard in sorted((OUT/'gsv_cache').glob('*.pt')):
        entry = torch.load(shard,map_location='cpu',weights_only=True)
        tokens[entry['indices'].numpy()] = entry['tokens'].numpy()
    tokens.flush()
    q,g = (np.asarray(plan[k]) for k in ('query_rows','gallery_rows'))
    scores = np.empty((2,*candidates.shape),np.float32)
    flat = candidates.reshape(-1)
    for start in range(0,len(flat),local.PAIR_BATCH):
        end = min(start+local.PAIR_BATCH,len(flat))
        indices = np.arange(start,end)
        query = q[indices//5]
        ref = g[flat[start:end]]
        left = F.normalize(torch.from_numpy(tokens[query].copy()).cuda().float(),dim=-1)
        right = F.normalize(torch.from_numpy(tokens[ref].copy()).cuda().float(),dim=-1)
        values = local.local_scores(left,right).T.cpu().numpy()
        scores.reshape(2,-1)[:,start:end] = values
        if start%4096 == 0:
            shared.write(OUT/'progress.json',dict(phase='gsv_pairs',pairs=end,total=len(flat)))
            print('GSV PAIRS',end,len(flat),flush=True)
    np.savez_compressed(path,candidates=candidates,appearance=scores[0],geometry=scores[1])
    return scores


def inputs(global_scores, appearance, geometry):
    n,k = global_scores.shape
    repeat = lambda a: np.broadcast_to(a[:,None],(n,k-1))
    parts = (global_scores[:,1:]-global_scores[:,:1], appearance[:,1:]-appearance[:,:1],
        geometry[:,1:]-geometry[:,:1], repeat(global_scores[:,0]-global_scores[:,1]),
        np.broadcast_to(np.arange(1,k)/(k-1),(n,k-1)),global_scores[:,1:],
        appearance[:,1:],geometry[:,1:],repeat(appearance[:,0]),repeat(geometry[:,0]),
        repeat(appearance.std(axis=1)),repeat(geometry.std(axis=1)))
    return np.stack(parts,axis=-1).astype(np.float32)


def build(name):
    if name == 'linear':
        return nn.Linear(len(FEATURES),1)
    return nn.Sequential(nn.Linear(len(FEATURES),32),nn.GELU(),
                         nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))


@torch.inference_mode()
def predict(head, x, mean, std):
    return head(torch.from_numpy((x-mean)/std)).squeeze(-1).numpy()


def select_threshold(scores, truth):
    choice = scores.argmax(axis=1)+1
    confidence = scores.max(axis=1)
    benefit = truth[np.arange(len(truth)),choice].astype(int)-truth[:,0]
    thresholds = np.unique(confidence[confidence>0])
    best_net, best_changes, threshold = 0,0,None
    for t in thresholds:
        switched = confidence >= t
        net, count = int(benefit[switched].sum()),int(switched.sum())
        if net>best_net or (net==best_net and count<best_changes):
            best_net,best_changes,threshold = net,count,float(t)
    return threshold


def outcomes(scores, truth, threshold):
    choice = scores.argmax(axis=1)+1
    enabled = scores.max(axis=1)>=threshold if threshold is not None else np.zeros(len(truth),bool)
    choice[~enabled]=0
    return dict(correct=int(truth[np.arange(len(truth)),choice].sum()),switched=int(enabled.sum()),
        vs_baseline=shared.exact_paired(truth[:,0].tolist(),truth[np.arange(len(truth)),choice].tolist()))


def fit(global_scores, evidence, candidates, plan):
    checkpoint = OUT/'reliability.pt'
    if checkpoint.exists():
        if shared.sha(checkpoint) != shared.read(OUT/'fit_summary.json')['checkpoint_sha256']:
            raise ValueError('Reliability checkpoint changed')
        return torch.load(checkpoint,map_location='cpu',weights_only=True)
    x = inputs(global_scores,*evidence)
    truth = candidates == np.asarray(plan['positive_gallery_indices'])[:,None]
    groups = np.asarray(plan['query_place_groups'])
    identities = np.unique(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(identities)
    n = len(identities)
    partitions = dict(train=np.isin(groups,identities[:int(.6*n)]),
        calibration=np.isin(groups,identities[int(.6*n):int(.8*n)]),
        validation=np.isin(groups,identities[int(.8*n):]))
    mean = x[partitions['train']].reshape(-1,len(FEATURES)).mean(axis=0)
    std = x[partitions['train']].reshape(-1,len(FEATURES)).std(axis=0).clip(1e-5)
    xx = torch.from_numpy(((x[partitions['train']]-mean)/std).reshape(-1,len(FEATURES)))
    tt = truth[partitions['train']]
    yy = torch.from_numpy((tt[:,1:].astype(np.float32)-tt[:,:1]).reshape(-1,1))
    weights = torch.where(yy != 0,10.,1.)
    models,summary,thresholds = {},{},{}
    for name in ('linear','mlp'):
        torch.manual_seed(SEED)
        head = build(name)
        optimizer = torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-3)
        generator = torch.Generator().manual_seed(SEED)
        for epoch in range(EPOCHS):
            for ids in torch.randperm(len(xx),generator=generator).split(512):
                optimizer.zero_grad(set_to_none=True)
                loss = ((head(xx[ids])-yy[ids]).square()*weights[ids]).mean()
                loss.backward()
                optimizer.step()
        head.eval()
        scores = predict(head,x,mean,std)
        threshold = select_threshold(scores[partitions['calibration']],truth[partitions['calibration']])
        thresholds[name] = threshold
        models[name] = head.state_dict()
        summary[name] = {key: outcomes(scores[mask],truth[mask],threshold) for key,mask in partitions.items()}
        print('FIT',name,summary[name],flush=True)
    saved = dict(models=models,mean=torch.from_numpy(mean),std=torch.from_numpy(std),thresholds=thresholds)
    shared.readout.atomic_save(checkpoint,saved)
    shared.write(OUT/'fit_summary.json',dict(checkpoint_sha256=shared.sha(checkpoint),
        partitions={key:dict(queries=int(mask.sum()),places=len(np.unique(groups[mask])),
                    baseline_errors=int((~truth[mask,0]).sum())) for key,mask in partitions.items()},
        results=summary,thresholds=thresholds))
    return saved


def public_evaluate(saved):
    summary={}
    for ds in shared.retrieval.benchmark_datasets(322):
        folder=coverage.OUT/f'{ds.dataset_name}_322'
        shared.verify(folder)
        with np.load(folder/'all_scores.npz',allow_pickle=False) as z:
            x=inputs(z['global_scores'],z['appearance'],z['geometry'])
            truth=np.asarray([np.isin(row,gt) for row,gt in zip(z['candidates'],ds.ground_truth)])
        result={}
        for name,weights in saved['models'].items():
            head=build(name)
            head.load_state_dict(weights)
            head.eval()
            scores=predict(head,x,saved['mean'].numpy(),saved['std'].numpy())
            result[name]=outcomes(scores,truth,saved['thresholds'][name])
            if 'pitts' in ds.dataset_name:
                subset=shared.audit_query_subset()
                result[name]['yaw_subset']=outcomes(scores[subset],truth[subset],saved['thresholds'][name])
        summary[ds.dataset_name]=result
    shared.write(OUT/'public_results.json',summary)
    print('PUBLIC',summary,flush=True)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free<3072 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError('Expected configured GPU with at least 3 GiB free')
        torch.cuda.set_per_process_memory_fraction(2048*1024**2/torch.cuda.get_device_properties(0).total_memory,0)
        torch.backends.cuda.matmul.allow_tf32=False
        args=shared.rules.settings(True)
        data,_,source=shared.rules.context(args)
        plan=source['config']['plan']
        shared.verify(coverage.OUT)
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),
            prior=shared.sha(coverage.OUT/'completed.json'),a1=shared.sha(shared.budget.ARM/'completed.json'),
            plan=plan,features=list(FEATURES),seed=SEED,epochs=EPOCHS,
            split=[.6,.2,.2],threshold='maximize calibration net gain; retain baseline for no positive net',
            scope='Exploratory fixed GSV-only fit, threshold and held-out validation, then exposed public validation'),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        model=shared.intervention.build(args,torch.device('cuda'))
        base,coords=encode(model,data,plan)
        candidates,global_scores=mine(base,coords,plan)
        evidence=score_gsv(candidates,plan)
        saved=fit(global_scores,evidence,candidates,plan)
        public_evaluate(saved)
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
