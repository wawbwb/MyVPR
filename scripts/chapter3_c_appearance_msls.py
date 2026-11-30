"""Repeat the fixed appearance diagnosis on the exposed MSLS development queries."""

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

from scripts import chapter3_c_appearance_screen as screen

anchor,shared=screen.anchor,screen.shared
SOURCE=anchor.OUT/'msls-val_322'
OUT=Path('logs/chapter3_c_appearance_msls_v1')


@torch.inference_mode()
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
            raise ValueError('Expected configured GPU with at least 4 GiB free')
        torch.cuda.set_per_process_memory_fraction(.2,0)
        dataset=shared.retrieval.benchmark_datasets(322)[0]
        identity=shared.verify(SOURCE)
        if identity['data']!=shared.retrieval.metadata(dataset):
            raise ValueError('MSLS paths or ground truth changed')
        shared.open_contract(OUT,dict(code=shared.code_hash(Path(__file__)),
            perturbation_code=shared.code_hash(Path(screen.__file__)),
            source=shared.sha(SOURCE/'completed.json'),conditions=list(screen.CONDITIONS),
            scope='Same predefined synthetic conditions on exposed MSLS development queries'),True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        base=np.empty((len(dataset),12288),np.float32)
        if shared.retrieval.load_shards(SOURCE/'boq',len(dataset),base)!=len(dataset):
            raise ValueError('Incomplete MSLS reference descriptors')
        bank=torch.from_numpy(base[:dataset.num_references]).cuda()
        model=shared.intervention.build(shared.rules.settings(True),torch.device('cuda'))
        folder=OUT/'query_cache'
        folder.mkdir(exist_ok=True)
        loader=DataLoader(Subset(dataset,range(dataset.num_references,len(dataset))),
                          batch_size=12,num_workers=4)
        values={c:[] for c in screen.CONDITIONS}
        for batch,(images,ids) in enumerate(loader):
            path=folder/f'{batch:04d}.pt'
            if path.exists():
                entry=torch.load(path,map_location='cpu',weights_only=True)
                if not torch.equal(entry['indices'],ids):
                    raise ValueError('Cached MSLS query order changed')
            else:
                images=images.cuda()
                entry=dict(indices=ids,descriptors={})
                for condition in screen.CONDITIONS:
                    entry['descriptors'][condition]=torch.cat([
                        model.readout(anchor.enhanced(model,part)).cpu()
                        for part in screen.perturb(images,condition).split(4)])
                shared.readout.atomic_save(path,entry)
            for condition in values:
                values[condition].append(entry['descriptors'][condition].numpy())
            if (batch+1)%8==0:
                shared.write(OUT/'progress.json',dict(phase='appearance_queries',
                    queries=sum(len(x) for x in values['clean']),total=len(dataset.ground_truth)))
                print('ENCODE',sum(len(x) for x in values['clean']),len(dataset.ground_truth),flush=True)
        values={c:np.concatenate(parts) for c,parts in values.items()}
        torch.testing.assert_close(torch.from_numpy(values['clean']),
            torch.from_numpy(base[dataset.num_references:]),rtol=1e-5,atol=1e-6)
        metrics={}
        for condition,features in values.items():
            predictions=np.concatenate([(torch.from_numpy(part).cuda()@bank.T).topk(20,dim=1).indices.cpu().numpy()
                                        for part in np.array_split(features,np.arange(64,len(features),64))])
            hits=np.asarray([[np.isin(row[:k],gt).any() for k in (1,5,10,20)]
                             for row,gt in zip(predictions,dataset.ground_truth)])
            metrics[condition]=dict(correct=int(hits[:,0].sum()),queries=len(hits),
                outcomes=hits[:,0].tolist(),recall=hits.mean(axis=0).tolist(),
                descriptor_l2_mean=float(np.linalg.norm(features-values['clean'],axis=1).mean()))
        if metrics['clean']['outcomes']!=shared.read(SOURCE/'boq.json')['outcomes']:
            raise ValueError('Clean MSLS retrieval differs from archived A1+B')
        for condition,row in metrics.items():
            row['vs_clean']=shared.exact_paired(metrics['clean']['outcomes'],row['outcomes'])
        shared.write(OUT/'comparison.json',metrics)
        shared.write(OUT/'progress.json',dict(phase='complete'))
        shared.seal(OUT)
        print('RESULT', {c:dict(correct=r['correct'],delta=r['vs_clean']['net'],l2=r['descriptor_l2_mean'])
                         for c,r in metrics.items()},flush=True)


if __name__=='__main__':
    main()
