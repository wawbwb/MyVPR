"""Transfer frozen regional PCA and CCA projections to Pitts30k-test."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_regional_projection_controls as controls
from scripts import chapter3_c_protected_metric_test as fixed

s, prior = controls.s, controls.prior
OUT=Path('logs/chapter3_c_regional_projection_test_v1')


def encode(ds, base):
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    region=fixed.transfer.region
    head=region.predictor.load_head().cuda().eval()
    output=[]
    for step,(images,ids) in enumerate(DataLoader(ds,batch_size=4,num_workers=4)):
        layers=region.selected_features(model,images.cuda())
        last=layers[-1]
        _,_,raw=model.neck(layers)
        pred=head(region.predictor.regional_features(last)).squeeze(-1)
        weight=region.predictor.multipliers(last[:,:1],raw.norm(dim=1,keepdim=True).cpu(),
                                            pred.cpu(),ids.tolist())[1]
        feat=(last+s.budget.allocate(last*(1-4e-6),raw,weight.cuda())).contiguous()
        if step%500==0:
            np.testing.assert_allclose(model.readout(feat).cpu().numpy(),base[ids.numpy()],
                                       rtol=.001,atol=3e-5)
            print('encoded',int(ids[-1])+1,'/',len(ds),flush=True)
        output.append(F.normalize(F.adaptive_avg_pool2d(feat,2),dim=1).mean((2,3)).cpu())
    return torch.cat(output)


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3000*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    ds=fixed.transfer.PittsburghDataset(Path('datasets/pitts30k-test'),
                                        fixed.transfer.replication.old.res.input_transform(322))
    base=torch.load(fixed.OUT/'regional_base.pt',weights_only=True,mmap=True).numpy()
    assert len(base)==len(ds)
    models=torch.load(controls.OUT/'weights.pt',weights_only=True,map_location='cpu')
    cache=OUT/'regional_mean.pt'
    if not cache.exists():
        s.readout.atomic_save(cache,encode(ds,base))
    regional=F.normalize(torch.load(cache,weights_only=True).cuda())
    banks={'base':None,'raw':regional}
    banks.update({name:F.normalize((regional-mean.cuda())@projection.cuda())
                  for name,(mean,projection) in models.items()})
    g=np.arange(ds.num_references)
    q=np.arange(ds.num_references,len(ds))
    result=prior.search(base,q,g,ds.ground_truth,banks)
    baseline=result['base']
    with np.load(fixed.OUT/'hits.npz') as old:
        np.testing.assert_array_equal(baseline,old['base'])
    report={k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                   lost=(baseline&~v).sum(0).tolist()) for k,v in result.items()}
    np.savez_compressed(OUT/'hits.npz',**result)
    s.write(OUT/'summary.json',report)
    print({k:v['correct'] for k,v in report.items()},flush=True)


if __name__=='__main__':
    main()
