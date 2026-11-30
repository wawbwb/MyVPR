"""Scale the same frozen C feature corrections before BoQ, with matched controls."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch

from scripts import chapter3_c_spatial_relation as original

shared=original.shared
SOURCE=original.OUT
OUT=Path('logs/chapter3_c_spatial_scale_v1')
SCALES=(.25,.5)
ARMS=('boq',)+tuple(f'{arm}_{scale:g}' for scale in SCALES for arm in original.ARMS[1:])


@torch.inference_mode()
def describe(model,projection,heads,images):
    result={arm:[] for arm in ARMS}
    norms=[]
    for part in images.cuda().split(4):
        features=original.enhanced(model,part)
        base=model.readout(features)
        result['boq'].append(base.cpu().numpy())
        deltas={arm:head(features)[1] for arm,head in heads.items()}
        current=[]
        for scale in SCALES:
            for arm in original.ARMS[1:]:
                modified=(features+scale*deltas[arm]).contiguous()
                descriptor=model.readout(modified)
                result[f'{arm}_{scale:g}'].append(descriptor.cpu().numpy())
                current.append((descriptor-base).norm(dim=1).cpu().numpy())
        norms.append(np.stack(current,axis=1))
    return [np.concatenate(result[arm]) for arm in ARMS],np.concatenate(norms)


def comparisons(rows):
    results={}
    for scale in SCALES:
        target=f'spatial_{scale:g}'
        results[f'{scale:g}']={arm:shared.exact_paired(rows[arm]['outcomes'],rows[target]['outcomes'])
                              for arm in ('boq',f'channel_{scale:g}',f'shuffled_{scale:g}')}
    return dict(counts={a:sum(v['outcomes']) for a,v in rows.items()},
                recall={a:v['recall'] for a,v in rows.items()},spatial_vs=results)


def summarize():
    summary={}
    subset=shared.audit_query_subset()
    for dataset in ('msls-val_322','pitts30k-val_322'):
        current=shared.read(OUT/dataset/'comparison.json')
        old=shared.read(SOURCE/dataset/'comparison.json')
        rows={a:shared.read(OUT/dataset/f'{a}.json')['outcomes'] for a in ARMS}
        for a in original.ARMS[1:]:
            rows[f'{a}_1']=shared.read(SOURCE/dataset/f'{a}.json')['outcomes']
        counts={a:sum(v) for a,v in rows.items()}
        comparisons_by_scale={}
        for scale in (*SCALES,1):
            target=f'spatial_{scale:g}'
            comparisons_by_scale[f'{scale:g}']={
                a:shared.exact_paired(rows[a],rows[target])
                for a in ('boq',f'channel_{scale:g}',f'shuffled_{scale:g}')}
        record=dict(queries=len(rows['boq']),counts=counts,spatial_vs=comparisons_by_scale,
                    scaled_descriptor_l2=current['descriptor_update_mean_l2'],
                    original_descriptor_l2=old['descriptor_update_mean_l2'])
        if 'pitts' in dataset:
            short={a:[v[i] for i in subset] for a,v in rows.items()}
            record['yaw_subset']=dict(queries=len(subset),counts={a:sum(v) for a,v in short.items()},
                spatial_vs={f'{scale:g}':{a:shared.exact_paired(short[a],short[f'spatial_{scale:g}'])
                    for a in ('boq',f'channel_{scale:g}',f'shuffled_{scale:g}')} for scale in (*SCALES,1)})
        summary[dataset]=record
    shared.write(OUT/'comparison.json',summary)
    print('SUMMARY',summary,flush=True)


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
        if free<4096 or os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
            raise ValueError(f'Expected established GPU with at least 4 GiB free; actual {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.2,0)
        shared.verify(SOURCE)
        checkpoint=SOURCE/'readout.pt'
        expected=shared.read(SOURCE/'training_summary.json')['checkpoint_sha256']
        if shared.sha(checkpoint)!=expected:
            raise ValueError('Original fitted C weights changed')
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),
            source=shared.sha(SOURCE/'completed.json'),weights=expected,scales=list(SCALES),
            mode='features + scale * frozen_C_delta, followed by original frozen BoQ',
            shared=shared.code_hash(Path(original.__file__)),scope='exposed validation amplitude diagnosis'),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        if not (OUT/'readout.pt').exists():
            shutil.copyfile(checkpoint,OUT/'readout.pt')
        if shared.sha(OUT/'readout.pt')!=expected:
            raise ValueError('C checkpoint copy differs')
        args=shared.rules.settings(True)
        model=shared.intervention.build(args,torch.device('cuda'))
        heads=original.heads_for('cuda')
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
        for arm,head in heads.items():
            head.load_state_dict(weights[arm])
            head.eval()
        sample=torch.load(SOURCE/'training_cache/0000.pt',map_location='cpu',weights_only=True,mmap=True)
        with torch.inference_mode():
            features=sample['features'][:4].cuda()
            base=model.readout(features)
            torch.testing.assert_close(base,sample['base'][:4].cuda(),rtol=1e-5,atol=1e-6)
            for arm,head in heads.items():
                _,delta=head(features)
                for scale in SCALES:
                    actual=(scale*delta).flatten(1).norm(dim=1)/features.flatten(1).norm(dim=1)
                    if not bool((actual<=.025*scale+1e-6).all()):
                        raise ValueError('Scaled feature correction exceeds its allowed norm')
            zero=model.readout((features+0*delta).contiguous())
            torch.testing.assert_close(zero,base,rtol=0,atol=0)
        print('GPU ready',free,'MiB; fixed-weight feature scaling checks passed',flush=True)
        reader=shared.readout
        reader.OUT,reader.ARMS=OUT,ARMS
        reader.describe,reader.pair_results=describe,comparisons
        for ds in shared.retrieval.benchmark_datasets(322):
            reader.public_benchmark(model,None,heads,ds,322,args.workers)
        summarize()
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)


if __name__=='__main__':
    main()
