"""Place-disjoint diagnostic of the correction budget and training objective."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_protected_metric as protected

prior,m,s=protected.prior,protected.m,protected.s
OUT=Path('logs/chapter3_c_metric_capacity_v1')
SCALES=(1.,2.,4.)


def summarize(x, models):
    ids=torch.arange(len(x),device=x.device)
    same=ids[:,None]//4==ids[None,:]//4
    pos=ids[:,None]//4*4+(ids[:,None]%4+torch.arange(1,4,device=x.device))%4
    def margins(z):
        score=z@z.T
        return score.gather(1,pos)-score.masked_fill(same,-torch.inf).amax(1,keepdim=True)
    before=margins(x)
    orig=before>0
    hits={'base':orig.cpu().numpy()}
    report={'base':int(orig.sum()),'trials':orig.numel()}
    for name,model in models.items():
        endpoint=model(x)
        tangent=endpoint/(endpoint*x).sum(1,keepdim=True)-x
        active=(tangent.norm(dim=1)>.0349).float().mean().item()
        report[name]={'cap_fraction':active}
        for factor in SCALES:
            after=margins(F.normalize(x+factor*tangent))
            correct=after>0
            fixed,lost=int((correct&~orig).sum()),int((~correct&orig).sum())
            report[name][str(factor)]=[fixed,lost,fixed-lost]
            hits[f'{name}_{factor}']=correct.cpu().numpy()
    return report,hits


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    data=torch.load(m.OUT/'train.pt',weights_only=True)
    split=np.random.default_rng(301).permutation(len(data['places']))
    train,dev,held=[(p[:,None]*4+np.arange(4)).ravel() for p in (split[:200],split[200:390],split[390:])]
    x=F.normalize(data['target'].cuda())
    # Refit once on the training partition. The earlier public models trained on all 586 places.
    models={f'{arm}_{seed}':fit(x[train],seed) for arm,fit in
            [('original',lambda z,t:prior.train(z,t,False)),('protected',protected.train)] for seed in m.SEEDS}
    with torch.inference_mode():
        dev_report,da=summarize(x[dev],models)
        chosen={arm:max(SCALES,key=lambda a:sum(dev_report[f'{arm}_{seed}'][str(a)][2] for seed in m.SEEDS))
                for arm in ('original','protected')}
        held_report,ha=summarize(x[held],models)
    np.savez_compressed(OUT/'dev.npz',**da)
    np.savez_compressed(OUT/'held.npz',**ha)
    output=dict(selected=chosen,dev=dev_report,held=held_report)
    s.write(OUT/'summary.json',output)
    print(output,flush=True)


if __name__=='__main__':
    main()
