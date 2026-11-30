"""Evaluate both frozen ranking objectives on the complete Pitts30k test gallery."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_protected_metric as protected
from scripts import chapter3_c_mid_test_transfer as transfer

prior, s = protected.prior, protected.s
OUT = Path('logs/chapter3_c_protected_metric_test_v1')


def encode(dataset):
    model = s.intervention.build(s.rules.settings(True), torch.device('cuda')).eval()
    region = transfer.region
    head = region.predictor.load_head().cuda().eval()
    descriptors = torch.empty((len(dataset),12288),dtype=torch.float32)
    for i,(images,ids) in enumerate(DataLoader(dataset,batch_size=4,num_workers=4)):
        images = images.cuda()
        layers = region.selected_features(model,images)
        last = layers[-1]
        _,_,raw = model.neck(layers)
        pred = head(region.predictor.regional_features(last)).squeeze(-1)
        w = region.predictor.multipliers(last[:,:1],raw.norm(dim=1,keepdim=True).cpu(),
                                         pred.cpu(),ids.tolist())[1]
        feat = (last+s.budget.allocate(last*(1-4e-6),raw,w.cuda())).contiguous()
        descriptors[ids] = model.readout(feat).cpu()
        if i%500==0:
            expected = region.encode(model,head,images,ids.tolist())[1]
            np.testing.assert_allclose(descriptors[ids].numpy(),expected,rtol=.001,atol=3e-5)
            print('encoded',int(ids[-1])+1,'/',len(dataset),flush=True)
    return descriptors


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
    ds = transfer.PittsburghDataset(Path('datasets/pitts30k-test'),transfer.replication.old.res.input_transform(322))
    cache = OUT/'regional_base.pt'
    if not cache.exists():
        s.readout.atomic_save(cache,encode(ds))
    base = torch.load(cache,weights_only=True,mmap=True).numpy()
    g,q = base[:ds.num_references],base[ds.num_references:]
    result = {'base':prior.hits(g,q,ds.ground_truth,None)}
    with np.load(transfer.OUT/'test_hits.npz') as archived:
        np.testing.assert_array_equal(result['base'],archived['base'])
    for arm,folder in [('original',prior.OUT),('protected',protected.OUT)]:
        state = torch.load(folder/'weights.pt',weights_only=True,map_location='cpu')
        for seed in protected.m.SEEDS:
            model = prior.MetricResidual(base.shape[1]).cuda().eval()
            key = f'true_{seed}' if arm=='original' else str(seed)
            model.load_state_dict(state[key])
            result[f'{arm}_{seed}'] = prior.hits(g,q,ds.ground_truth,model)
    baseline = result['base']
    report = {k:dict(correct=v.sum(0).tolist(),fixed=(v&~baseline).sum(0).tolist(),
                     lost=(baseline&~v).sum(0).tolist()) for k,v in result.items()}
    np.savez_compressed(OUT/'hits.npz',**result)
    s.write(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
