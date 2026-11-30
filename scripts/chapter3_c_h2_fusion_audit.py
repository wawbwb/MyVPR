"""Separate independent H2 ensembles from the co-trained branch/merge effects."""
import fcntl
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_dual_probes as dual

single, s = dual.single, dual.s
OUT = Path('logs/chapter3_c_h2_fusion_audit_v1')
ARMS = ('seed42','seed43','left','right')


def heads_for(paths):
    torch.manual_seed(43)
    new = single.Probe(128).cuda()
    path = OUT/'seed43.pt'
    if path.exists():
        new.load_state_dict(torch.load(path,weights_only=True))
    else:
        opt = torch.optim.AdamW(new.parameters(),lr=.001,weight_decay=.0001)
        lossfn = s.VPRLossFunction()
        for step in range(single.STEPS):
            row = torch.load(paths[step%len(paths)],weights_only=True,mmap=True)
            x = row['maps']['h2'].cuda().float()
            opt.zero_grad(set_to_none=True)
            pred = torch.cat([new(v) for v in x.split(8)])
            loss = s.gps_filtered_retrieval(lossfn,pred,row['labels'].cuda(),row['coords'].numpy())
            if not loss.isfinite():
                raise ValueError('Nonfinite H2 loss')
            loss.backward()
            opt.step()
        s.readout.atomic_save(path,new.state_dict())
    old = single.Probe(128)
    state = torch.load(single.OUT/'heads.pt',map_location='cpu',weights_only=True)
    old.load_state_dict({k.removeprefix('h2.'):v for k,v in state.items() if k.startswith('h2.')})
    pair = dual.Dual()
    prefix = 'models.h2pair.'
    state = torch.load(dual.OUT/'heads.pt',map_location='cpu',weights_only=True)
    pair.load_state_dict({k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)})
    return nn.ModuleDict(dict(seed42=old,seed43=new,left=pair.left,right=pair.right)).cuda().eval()


@torch.inference_mode()
def encode(stages,heads,images):
    buf = {k:[] for k in ('base',*ARMS)}
    for chunk in images.split(4):
        maps = stages(chunk.cuda())
        buf['base'].append(stages.model.readout(maps['final']).cpu())
        x = maps['h2'].half().float()
        for k,h in heads.items():
            buf[k].append(h(x).cpu())
    return {k:torch.cat(v) for k,v in buf.items()}


@torch.inference_mode()
def ensembles(ds):
    tag = ds.dataset_name+'_322'
    folder = OUT/tag
    base = np.empty((len(ds),12288),np.float32)
    assert s.retrieval.load_shards(dual.graph.PUBLIC/tag/'boq',len(ds),base)==len(ds)
    vectors = {k:[] for k in (*ARMS,'merged')}
    for start in range(0,len(ds),64):
        name = f'{start:05}.npz'
        with np.load(folder/name) as a, np.load(dual.OUT/tag/name) as b:
            for k in ARMS:
                vectors[k].append(a[k])
            vectors['merged'].append(b['h2pair'])
    bank = {k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in vectors.items()}
    bank['base'] = torch.from_numpy(base).cuda()
    n = ds.num_references
    rows = {}
    for i in range(n,len(ds),64):
        truth = ds.ground_truth[i-n:i-n+64]
        scores = {k:v[i:i+64]@v[:n].T for k,v in bank.items()}
        for k,a,b in [('duplicate','seed42','seed42'),('independent','seed42','seed43'),
                      ('bypass','left','right')]:
            scores[k] = (scores[a]+scores[b])*.5
        assert torch.equal(scores['seed42'],scores['duplicate'])
        for k,score in scores.items():
            for label,w in [('solo',1.),('primary',.01),('secondary',.05)]:
                v = (1-w)*scores['base']+w*score
                rows.setdefault(k+'_'+label,[]).extend(dual.hits(v,truth))
    old = s.read(single.OUT/tag/'outcomes.json')
    olddual = s.read(dual.OUT/tag/'outcomes.json')
    rows['base_primary'] = old['base']
    for new,prior in [('solo','solo'),('primary','cal'),('secondary','fixed')]:
        assert rows['seed42_'+new]==old['h2_'+prior]
        assert rows['merged_'+new]==olddual['h2pair_'+prior]
    def summarize(group):
        return dict(counts={k:sum(v) for k,v in group.items()},
                    primary_vs_base={k:s.exact_paired(group['base_primary'],v) for k,v in group.items()
                                     if k.endswith('_primary')},
                    ensemble_vs_single=s.exact_paired(group['seed42_primary'],group['independent_primary']),
                    bypass_vs_merge=s.exact_paired(group['merged_primary'],group['bypass_primary']))
    result = dict(all=summarize(rows))
    if tag.startswith('pitts'):
        ix = s.audit_query_subset()
        result['yaw'] = summarize({k:[v[i] for i in ix] for k,v in rows.items()})
    s.write(folder/'ensemble_outcomes.json',rows)
    s.write(OUT/(tag+'_summary.json'),result)
    print('AUDIT',tag,result['all']['counts'],flush=True)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(5)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu = s.budget.GPU
        free = int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                                            '--format=csv,noheader,nounits'],text=True))
        if free<4800 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise RuntimeError(f'GPU availability: {free}')
        torch.cuda.set_per_process_memory_fraction(.16)
        s.verify(single.OUT)
        contract = s.verify(dual.OUT)
        paths = [single.OUT/'train'/f'{i:03}.pt' for i in range(single.BATCHES)]
        assert [s.sha(p) for p in paths]==contract['train_shards']
        s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(dual.OUT/'completed.json'),
            source_single=s.sha(single.OUT/'completed.json'),seed=43,steps=single.STEPS,
            locked_weights=[.01,.05]),True)
        if (OUT/'completed.json').exists():
            s.verify(OUT)
            return
        heads = heads_for(paths)
        print('TRAINED independent seed 43',flush=True)
        model = s.intervention.build(s.rules.settings(True),torch.device('cuda'))
        before = single.tensor_hash(model)
        stages = single.Stages(model)
        for ds in s.retrieval.benchmark_datasets(322):
            dual.benchmark(stages,heads,ds,.01,arms=ARMS,encoder=encode,output=OUT)
            ensembles(ds)
        assert before==single.tensor_hash(model)
        s.seal(OUT)
        s.verify(OUT)


if __name__=='__main__':
    main()
