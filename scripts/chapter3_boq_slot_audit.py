"""Audit BoQ output slots on GSV with disjoint reference sets and no fitting."""

import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_region_budget_pilot as budget
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import MatchedPlaces, code_hash, read, seal, sha, verify, write
from src.models.official_boq import native_feature_layout
from src.official_layer_selection import selected_features
from src.slgd_hard_protocol import distance_metres

OUT = Path('logs/chapter3_boq_slot_audit_v1')
BASELINE = Path('logs/chapter3_boq_context_readout_v2')
TOP_K = 32
LENGTH = .01
RANDOM_DRAWS = 4


@torch.inference_mode()
def encode(model, places, plan, phase):
    ids = list(dict.fromkeys([*plan, *(j for v in plan.values() for j in v)]))
    gallery, slots, coords = {}, {}, {}
    loader = DataLoader(Subset(places, ids), batch_size=None, num_workers=4)
    boq = model.visual.aggregator
    for i, (key, (images, _, meta)) in enumerate(zip(ids, loader), 1):
        layers = selected_features(model, images.cuda())
        x = layers[-1]
        _, _, residual = model.neck(layers)
        delta = budget.allocate(x*(1-4e-6), residual, torch.ones_like(residual[:,0]))
        enhanced = (x+delta).contiguous()
        tokens = boq.proj_c(native_feature_layout(enhanced))
        tokens = boq.norm_input(tokens.flatten(2).transpose(1,2))
        all_slots = []
        for block in boq.boqs:
            tokens, attended, _ = block(tokens)
            all_slots.append(attended)
        combined = torch.cat(all_slots, dim=1)
        raw = boq.fc(combined.transpose(1,2)).flatten(1)
        feat = F.normalize(raw, dim=1)
        if i == 1:
            torch.testing.assert_close(feat, model.readout(enhanced), rtol=1e-6, atol=1e-7)
        gallery[key] = feat.cpu()
        if key in plan:
            slots[key] = (combined.cpu(), raw.cpu())
        coords[key] = meta['coordinates'].numpy()
        if i % 4 == 0:
            write(OUT/'progress.json',dict(phase=f'{phase}_encoding',places=i,total=len(ids)))
    return gallery,slots,coords


def decomposition(tokens, raw, fc):
    contribution = torch.einsum('qc,kq->qck', tokens, fc.weight).flatten(1)
    bias = fc.bias.repeat(tokens.shape[1])
    torch.testing.assert_close(contribution.sum(dim=0) + bias, raw, atol=2e-5, rtol=2e-5)
    return contribution, bias


def margin(embedding, refs):
    score = embedding @ refs.T
    return score[...,0] - score[...,1:].amax(dim=-1)


def refs_for(key, view, negatives, gallery, coords):
    if any(float(distance_metres(coords[key],coords[j]).min())<25 for j in negatives):
        raise ValueError('A reference negative lies within the excluded GPS radius')
    return [torch.cat((gallery[key][[(view+1+i)%4]],
             *[gallery[j] for j in negatives[i::2]])).cuda() for i in range(2)]


def magnitude_matched(base, selected):
    tangent = selected - (selected @ base) * base
    norm = tangent.norm()
    if norm < 1e-6:
        raise ValueError('Selected-slot sum has no measurable tangent')
    dot = 1-LENGTH**2/2
    desc = F.normalize(dot*base+math.sqrt(1-dot**2)*tangent/norm,dim=0)
    if abs(float((desc-base).norm())-LENGTH)>2e-6:
        raise ValueError('Descriptor displacement mismatch')
    return desc


@torch.inference_mode()
def compare(plan, gallery, slots, coords, fc, fixed_scores=None):
    output, scores = [], []
    for key, negatives in plan.items():
        tokens, raw = slots[key]
        for view in intervention.ANCHOR_VIEWS:
            raw_query = raw[view].cuda()
            base = F.normalize(raw_query,dim=0)
            contributions, bias = decomposition(tokens[view].cuda(),raw_query,fc)
            ref = refs_for(key,view,negatives,gallery,coords)
            off = F.normalize(raw_query[None]-contributions,dim=1)
            influences = [margin(base,r)-margin(off,r) for r in ref]
            scores.extend(x.cpu() for x in influences)
            if fixed_scores is None:
                continue
            energy = contributions.norm(dim=1).topk(TOP_K).indices
            fixed = fixed_scores.topk(TOP_K).indices.cuda()
            generator = torch.Generator().manual_seed(42+4*key+view)
            random = [torch.randperm(len(contributions),generator=generator)[:TOP_K].cuda()
                      for _ in range(RANDOM_DRAWS)]
            best = [x.topk(TOP_K).indices for x in influences]
            base_trials = []
            for i in range(2):
                probe = ref[1-i]
                results = {'boq':float(margin(base,probe))}
                for name, indexes in (('guided',[best[i]]),('calibrated',[fixed]),
                                      ('energy',[energy]),('random',random)):
                    hard, soft = [], []
                    for selected in indexes:
                        values = contributions[selected].sum(dim=0)
                        hard.append(float(margin(F.normalize(values+bias,dim=0),probe)))
                        soft.append(float(margin(magnitude_matched(base,values),probe)))
                    results[f'hard_{name}'] = hard
                    results[f'soft_{name}'] = soft
                base_trials.append(results)
            output.append(dict(place=key,view=view,
                overlap=int(torch.isin(best[0],best[1]).sum()),trials=base_trials))
    return scores,output


def summarize(rows, scores):
    locations = np.asarray([r['place'] for r in rows])
    columns = {k:np.asarray([np.mean([np.mean(t[k]) for t in r['trials']]) for r in rows])
               for k in rows[0]['trials'][0]}
    comparisons = {}
    for form in ('hard','soft'):
        for name in ('guided','calibrated'):
            key = f'{form}_{name}'
            comparisons[key] = {c:intervention.estimate(columns[key]-columns[c],locations)
                for c in ('boq',f'{form}_energy',f'{form}_random')}
    return dict(queries=len(rows),places=len(set(locations)),reference_trials=2*len(rows),
        calibration_trials=len(scores),slots=scores[0].numel(),kept=TOP_K,
        mean_overlap=float(np.mean([r['overlap'] for r in rows])),
        mean_margin={k:float(v.mean()) for k,v in columns.items()},comparisons=comparisons)


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=budget.GPU:
        raise ValueError('Expected the established GPU UUID')
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free=int(subprocess.check_output(['nvidia-smi','-i',budget.GPU,'--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free<6144 or torch.cuda.device_count()!=1:
            raise ValueError(f'GPU has insufficient memory: {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.20,0)
        print(f'GPU ready with {free} MiB; no model training in this audit',flush=True)
        verify(BASELINE)
        source = verify(intervention.REFERENCE)
        args = rules.settings(True)
        data, cache, _ = rules.context(args)
        plans = {phase:{int(i):v for i,v in source['local_negatives'][phase].items()}
                 for phase in ('calibration','diagnostic')}
        place_sets = [{*plan,*(j for rows in plan.values() for j in rows)} for plan in plans.values()]
        if place_sets[0]&place_sets[1]:
            raise ValueError('Calibration and diagnostic place populations overlap')
        open_contract(OUT,dict(code=code_hash(Path(__file__)), source=sha(intervention.REFERENCE/'completed.json'),
            latest_c=sha(BASELINE/'completed.json'), a1=sha(budget.ARM/'completed.json'),kept=TOP_K,
            displacement=LENGTH, random_draws=RANDOM_DRAWS, mode='frozen_boQ_no_training'),True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        write(OUT/'progress.json',dict(phase='loading_frozen_A1'))
        model=intervention.build(args,torch.device('cuda'))
        places=MatchedPlaces(data,cache['train_indices'],99)
        fc=model.visual.aggregator.fc
        calibrated = encode(model,places,plans['calibration'],'calibration')
        scores, _ = compare(plans['calibration'],*calibrated,fc)
        fixed_scores = torch.stack(scores).mean(dim=0)
        write(OUT/'calibrated_slots.json',dict(influence=fixed_scores.tolist(),
                                              top_slots=fixed_scores.topk(TOP_K).indices.tolist()))
        dev = encode(model,places,plans['diagnostic'],'diagnostic')
        _, rows = compare(plans['diagnostic'],*dev,fc,fixed_scores)
        result = summarize(rows,scores)
        write(OUT/'query_margin.json',rows)
        write(OUT/'summary.json',result)
        print(result,flush=True)
        write(OUT/'progress.json',dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
