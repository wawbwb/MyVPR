"""Train paired single-image slot heads and evaluate matched-displacement retrieval."""

import copy
import fcntl
import hashlib
import math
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

from scripts import chapter3_boq_slot_audit as audit
from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_residual_readout as readout
from scripts import chapter3_resume_cpu_eval as retrieval
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import MatchedPlaces, code_hash, read, seal, sha, verify, write
from src.models.official_boq import native_feature_layout
from src.official_adaptation import exact_paired
from src.official_layer_selection import selected_features

OUT = Path('logs/chapter3_boq_slot_predictor_v1')
OLD_TRAIN = Path('logs/chapter3_region_predictor_v2')
ARMS = ('boq', 'fixed', 'content', 'fixed_content', 'shuffled', 'content_shuffled')
STEPS = 1024
SEED = 43


def standardize(values):
    return ((values - values.mean(dim=-1, keepdim=True))
            / values.std(dim=-1, keepdim=True).clamp_min(1e-8))


def make_heads(width):
    torch.manual_seed(SEED)
    head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU(),
                         nn.Linear(32, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return dict(content=head.cuda(), fixed_content=copy.deepcopy(head).cuda())


def get_plan():
    source = verify(intervention.REFERENCE)
    train = read(OLD_TRAIN/'contract.json')['training_plan']
    excluded = {int(key) for part in source['local_negatives'].values() for key in part}
    excluded.update(j for part in source['local_negatives'].values() for v in part.values() for j in v)
    # Some training reference locations were seen only as references in the
    # original calibration. Remove those anchors together with all their pairs.
    plan = {int(k):v for k,v in train.items() if int(k) not in excluded and not set(v)&excluded}
    if len(plan) < 32:
        raise ValueError('Insufficient training locations disjoint from both diagnostic splits')
    return plan


def labels(model, places, plan):
    path = OUT/'training_labels.pt'
    metadata = OUT/'training_labels.json'
    if path.exists():
        if read(metadata) != dict(sha256=sha(path), contract=sha(OUT/'contract.json')):
            raise ValueError('Slot label cache identity differs')
        return torch.load(path, map_location='cpu', weights_only=True)
    source_out = audit.OUT
    try:
        audit.OUT = OUT
        encoded = audit.encode(model, places, plan, 'slot_supervision')
    finally:
        audit.OUT = source_out
    influence, _ = audit.compare(plan, *encoded, model.visual.aggregator.fc)
    cached_slots = encoded[1]
    samples = torch.stack([cached_slots[k][0][v] for k in plan for v in intervention.ANCHOR_VIEWS])
    target = standardize(torch.stack(influence).view(len(samples), 2, -1).mean(dim=1))
    if target.shape != samples.shape[:2] or not bool(torch.isfinite(target).all()):
        raise ValueError('Invalid per-query slot ranking labels')
    data = dict(tokens=samples, targets=target)
    temp = path.with_name(path.name + '.tmp')
    torch.save(data,temp)
    write(metadata,dict(sha256=sha(temp),contract=sha(OUT/'contract.json')))
    temp.replace(path)
    return data


def fit(data, prior):
    path = OUT/'readout.pt'
    heads = make_heads(data['tokens'].shape[-1])
    if path.exists():
        if sha(path) != read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Head checkpoint checksum differs')
        saved = torch.load(path,map_location='cpu',weights_only=True)
        torch.testing.assert_close(saved['prior'],prior.cpu(),rtol=0.,atol=0.)
        for name, head in heads.items():
            head.load_state_dict(saved['heads'][name])
        return {a:h.eval() for a,h in heads.items()}
    trained = {a:torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01)
               for a,head in heads.items()}
    rng = torch.Generator().manual_seed(SEED)
    tokens = data['tokens'].clone().cuda()
    target = data['targets'].clone().cuda()
    losses = {a:[] for a in heads}
    for step in range(1,STEPS+1):
        index = torch.randint(len(tokens),(16,),generator=rng).cuda()
        for arm,head in heads.items():
            opt = trained[arm]
            opt.zero_grad(set_to_none=True)
            scores = head(tokens[index]).squeeze(-1)
            scores = scores - scores.mean(dim=1,keepdim=True)
            if arm == 'fixed_content':
                scores = scores + prior
            loss = F.mse_loss(scores,target[index])
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite slot supervision loss')
            loss.backward()
            opt.step()
            losses[arm].append(float(loss.detach()))
        if step % 128 == 0:
            write(OUT/'progress.json',dict(phase='paired_slot_training',steps=step,total=STEPS))
    temp = path.with_name(path.name+'.tmp')
    torch.save(dict(heads={a:h.state_dict() for a,h in heads.items()},prior=prior.cpu()),temp)
    summary = dict(steps=STEPS,queries=len(tokens), slots=tokens.shape[1],
        parameters_per_head=sum(p.numel() for p in heads['content'].parameters()),
        checkpoint_sha256=sha(temp),losses={a:[float(np.mean(v[:128])),float(np.mean(v[-128:]))]
                                          for a,v in losses.items()})
    write(OUT/'training_summary.json',summary)
    temp.replace(path)
    print('TRAINED',summary,flush=True)
    return {a:h.eval() for a,h in heads.items()}


@torch.inference_mode()
def tokens_and_base(model,images):
    boq = model.visual.aggregator
    layers = selected_features(model,images.cuda())
    last = layers[-1]
    _,_,residual = model.neck(layers)
    uniform = budget.allocate(last*(1-4e-6),residual,torch.ones_like(residual[:,0]))
    enhanced = (last+uniform).contiguous()
    tokens = boq.proj_c(native_feature_layout(enhanced))
    tokens = boq.norm_input(tokens.flatten(2).transpose(1,2))
    output = []
    for block in boq.boqs:
        tokens,slots,_ = block(tokens)
        output.append(slots)
    slots = torch.cat(output,dim=1)
    base = F.normalize(boq.fc(slots.transpose(1,2)).flatten(1),dim=1)
    return base,slots


def permutations(images,slots):
    grid = images[:, :, ::37, ::37].contiguous().numpy()
    rows = []
    for tile in grid:
        digest = hashlib.blake2b(tile.tobytes(),digest_size=8).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(digest,'little'))
        rows.append(torch.randperm(slots,generator=rng))
    return torch.stack(rows).cuda()


@torch.inference_mode()
def describe(model,prior,heads,images):
    fc = model.visual.aggregator.fc
    output, updates = [], []
    length = audit.LENGTH
    cosine = 1-length**2/2
    sine = math.sqrt(1-cosine**2)
    for part in images.split(4):
        base,tokens = tokens_and_base(model,part)
        content = heads['content'](tokens).squeeze(-1)
        combined = heads['fixed_content'](tokens).squeeze(-1) + prior
        order = permutations(part,tokens.shape[1])
        shuffled = combined.gather(1,order)
        content_shuffled = content.gather(1,order)
        desc, norms = [base.cpu().numpy()], []
        for scores in (prior.expand_as(content),content,combined,shuffled,content_shuffled):
            chosen = scores.argsort(dim=1,descending=True,stable=True)[:,:audit.TOP_K]
            mask = torch.zeros_like(scores).scatter_(1,chosen,1.)
            selected = F.linear(tokens.transpose(1,2)*mask[:,None],fc.weight).flatten(1)
            tangent = selected-(selected*base).sum(dim=1,keepdim=True)*base
            if bool((tangent.norm(dim=1)<1e-6).any()):
                raise ValueError('Degenerate selected slot sum')
            variant = F.normalize(cosine*base+sine*F.normalize(tangent,dim=1),dim=1)
            actual = (variant-base).norm(dim=1)
            if float((actual-length).abs().max())>2e-6:
                raise ValueError('Equal descriptor displacement check failed')
            desc.append(variant.cpu().numpy())
            norms.append(actual.cpu().numpy())
        output.append(desc)
        updates.append(np.stack(norms,axis=1))
    return [np.concatenate(a) for a in zip(*output)],np.concatenate(updates)


def pair_results(metrics):
    primary = 'fixed_content'
    comparisons = {a:exact_paired(metrics[a]['outcomes'],metrics[primary]['outcomes'])
                   for a in ARMS if a!=primary}
    return dict(counts={a:sum(x['outcomes']) for a,x in metrics.items()},
        recall={a:x['recall'] for a,x in metrics.items()}, primary_vs=comparisons,
        content_vs={a:exact_paired(metrics[a]['outcomes'],metrics['content']['outcomes'])
                    for a in ('boq','fixed','content_shuffled')})


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=budget.GPU:
        raise ValueError('Expected the established evaluation GPU')
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as shared, OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free=int(subprocess.check_output(['nvidia-smi','-i',budget.GPU,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if torch.cuda.device_count()!=1 or free<6144:
            raise ValueError(f'Insufficient shared GPU space: {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.20,0)
        print(f'GPU ready: {free} MiB free; two paired slot-head experiments',flush=True)
        verify(audit.OUT)
        verify(readout.B_REFERENCE)
        verify(budget.ARM)
        prior = standardize(torch.tensor(read(audit.OUT/'calibrated_slots.json')['influence'],
                                          device='cuda'))*.25
        args = rules.settings(True)
        data,cache,source = rules.context(args)
        plan = get_plan()
        open_contract(OUT,dict(code=code_hash(Path(__file__)),
            slot_audit=sha(audit.OUT/'completed.json'), audit_code=code_hash(Path(audit.__file__)),
            shared_runner=code_hash(Path(readout.__file__)),
            a1=sha(budget.ARM/'completed.json'), b_uniform=sha(readout.B_REFERENCE/'completed.json'),
            data_version=source['config']['metadata'], train_plan={str(k):v for k,v in plan.items()},
            steps=STEPS,seed=SEED,kept=audit.TOP_K,displacement=audit.LENGTH,prior_scale=.25,
            arms=list(ARMS)),True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json',dict(phase='loading_frozen_A1',train_places=len(plan)))
        model = intervention.build(args,torch.device('cuda'))
        places = MatchedPlaces(data,cache['train_indices'],99)
        print(f'Using {len(plan)} training locations disjoint from slot audit',flush=True)
        heads = fit(labels(model,places,plan),prior)
        probe = places[next(iter(plan))][0][:4]
        for size in (280,322):
            pixels=F.interpolate(probe,(size,size),mode='bicubic',align_corners=False,antialias=True)
            values,_=describe(model,prior,heads,pixels)
            for value in values:
                retrieval.validate_array(value,len(pixels))
        print('Both image sizes pass the shift and descriptor checks',flush=True)
        readout.OUT=OUT
        readout.ARMS=ARMS
        readout.describe=describe
        readout.pair_results=pair_results
        metrics={}
        for size in (322,280):
            for ds in retrieval.benchmark_datasets(size):
                metrics[f'{ds.dataset_name}_{size}']=readout.public_benchmark(model,prior,heads,ds,size,args.workers)
        metrics['gsv_development']=readout.gsv_development(
            model,prior,heads,data,source['config']['plan'],args.workers)
        primary_tests=('pitts30k-val_322','gsv_development')
        controls=('boq','fixed','shuffled')
        passed=all(metrics[d]['primary_vs'][a]['net']>0 for d in primary_tests for a in controls)
        passed &= all(metrics['msls-val_322']['primary_vs'][a]['net']>=0 for a in controls)
        write(OUT/'comparison.json',dict(metrics=metrics,screen_passed=passed,exploratory=True))
        write(OUT/'progress.json',dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
