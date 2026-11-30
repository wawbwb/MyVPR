"""Development-only direction ceiling and label-free gallery density correction."""
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_retrieval_gate as gate
from src.slgd_hard_protocol import distance_metres

fixed, shared = gate.fixed, gate.shared
OUT = Path('logs/chapter3_c_density_direction_audit_v1')


@torch.inference_mode()
def evaluate(bank):
    tag, values, q, g, truth, archived, coords = bank
    folder = fixed.OUT/tag
    shared.verify(folder)
    with np.load(folder/'graph.npz') as graph:
        ids, scores = graph['ids'], graph['scores']
    db = torch.from_numpy(values[g]).cuda()
    direction, features = gate.geometry(db, ids, scores)
    eligible = features[-1]
    density = torch.from_numpy(scores.mean(1)).cuda()
    shuffled = density[np.random.default_rng(42).permutation(len(g))]
    rows = {name: [] for name in ('base','oracle','fixed','density','shuffled')}
    theta = 2*math.asin(gate.CAP/2)
    for start in range(0,len(q),64):
        indices = q[start:start+64]
        query = torch.from_numpy(values[indices]).cuda()
        base = query @ db.T
        tangent = query @ direction.T
        end = torch.where(eligible, base*math.cos(theta)+tangent*math.sin(theta), base)
        # Along the short arc a stationary point may lie inside, including a minimum.
        phase = torch.atan2(tangent,base)
        maximum = torch.where(eligible & (phase>=0) & (phase<=theta),
                              torch.hypot(base,tangent), torch.maximum(base,end))
        minimum_angle = torch.remainder(phase+math.pi,2*math.pi)
        minimum = torch.where(eligible & (minimum_angle<=theta),
                              -torch.hypot(base,tangent),torch.minimum(base,end))
        positives = torch.zeros_like(base,dtype=torch.bool)
        for i, gt in enumerate(truth[start:start+len(indices)]):
            positives[i,gt] = True
        allowed = torch.ones_like(positives) if coords is None else (
            torch.from_numpy(distance_metres(coords[indices],coords[g])>=25).cuda() | positives)
        for name, logits in [('base',base),('fixed',end),('oracle',torch.where(positives,maximum,minimum)),
                             ('density',base-.5*density),('shuffled',base-.5*shuffled)]:
            top = logits.masked_fill(~allowed,-torch.inf).argmax(1,keepdim=True)
            rows[name].extend(positives.gather(1,top).flatten().tolist())
    assert rows['base']==archived
    assert rows['fixed']==shared.read(folder/'reciprocal_0.05.json')['outcomes']
    assert all(o or not b for o,b in zip(rows['oracle'],archived))
    def summary(r):
        return {k:dict(correct=sum(v),paired=shared.exact_paired(r['base'],v)) for k,v in r.items()}
    result = summary(rows)
    if tag.startswith('pitts'):
        subset = shared.audit_query_subset()
        result['yaw'] = summary({k:[v[i] for i in subset] for k,v in rows.items()})
    shared.write(OUT/(tag+'.json'),dict(outcomes=rows,summary=result))
    print(tag,{k:sum(v) for k,v in rows.items()},flush=True)
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=shared.budget.GPU
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                                          '--format=csv,noheader,nounits'],text=True))
        if free<4096 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise RuntimeError('GPU memory or identity mismatch')
        torch.cuda.set_per_process_memory_fraction(.16)
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),cap=gate.CAP,
            penalty=.5,neighbors=5,graph=shared.sha(fixed.OUT/'completed.json'),
            oracle='independent per reference per query, uses development labels'),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        result={}
        for bank in itertools.chain(fixed.public_banks(),(x() for x in [fixed.gsv_bank])):
            result[bank[0]]=evaluate(bank)
        shared.write(OUT/'summary.json',result)
        shared.seal(OUT)
        shared.verify(OUT)


if __name__=='__main__':
    main()
