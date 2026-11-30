"""Photometric half-channel normalization probe on frozen A+B."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d

from scripts import chapter3_c_appearance_msls as ms
from torch.utils.data import DataLoader

@torch.inference_mode()
def main():
    os.chdir(ROOT)
    s = d.s
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path) == s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()

    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = pool[np.random.default_rng(42).permutation(len(pool))][:64]
    stats, scales, sensitivity = [], [], []
    for place,(images,_,meta) in zip(pool.tolist(),d.loader(pool,ds,labels)):
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],atol=0,rtol=0)
        imgs = images[0].cuda()
        clean = ms.anchor.enhanced(model,imgs)
        torch.testing.assert_close(model.readout(clean).cpu(),bank['values'][4*place:4*place+4],rtol=.001,atol=.00003)
        changed = ms.anchor.enhanced(model,ms.screen.perturb(imgs,'combined'))
        sd,mu = torch.std_mean(clean,dim=(2,3),unbiased=False)
        sd2,mu2 = torch.std_mean(changed,dim=(2,3),unbiased=False)
        stats.append(mu)
        scales.append(sd)
        sensitivity.append(((mu2-mu).abs()+(sd2-sd).abs())/sd.clamp_min(.001))
    center = torch.cat(stats).mean(0)[None,:,None,None]
    scale = torch.cat(scales).mean(0)[None,:,None,None]
    order = torch.cat(sensitivity).mean(0).argsort(descending=True)
    half = len(order)//2
    selected = dict(sensitive=order[:half],insensitive=order[half:],random=torch.randperm(len(order),generator=torch.Generator().manual_seed(42))[:half].cuda())
    def encode(images):
        x = ms.anchor.enhanced(model,images)
        sd,mu = torch.std_mean(x,dim=(2,3),keepdim=True,unbiased=False)
        correction = .5*((x-mu)/sd.clamp_min(.001)*scale+center-x)
        result = dict(base=model.readout(x))
        for name,idx in selected.items():
            y = x.clone()
            y[:,idx] += correction[:,idx]
            result[name] = model.readout(y.contiguous())
        return result
    public = s.retrieval.benchmark_datasets(322)[0]
    assert s.verify(ms.SOURCE)['data']==s.retrieval.metadata(public)
    clean,changed = {},{}
    for images,idx in DataLoader(public,batch_size=4,num_workers=2):
        assert idx.tolist()==list(range(sum(len(x) for x in clean.get('base',[])),sum(len(x) for x in clean.get('base',[]))+len(idx)))
        for k,v in encode(images.cuda()).items():
            clean.setdefault(k,[]).append(v.cpu())
        query = images[idx>=public.num_references]
        if len(query):
            for k,v in encode(ms.screen.perturb(query.cuda(),'combined')).items():
                changed.setdefault(k,[]).append(v.cpu())
    results,records = {},{}
    for name in clean:
        full = torch.cat(clean[name])
        refs = full[:public.num_references].cuda()
        for condition,q in [('clean',full[public.num_references:]),('combined',torch.cat(changed[name]))]:
            pred = torch.cat([(part.cuda()@refs.T).topk(10).indices.cpu() for part in q.split(64)]).numpy()
            hit = np.array([[np.isin(row[:k],gt).any() for k in (1,10)] for row,gt in zip(pred,public.ground_truth)])
            key = condition+'_'+name
            records[key] = hit
            baseline = records[condition+'_base']
            results[key] = dict(correct=hit.sum(0).tolist(),fixed=(hit&~baseline).sum(0).tolist(),lost=(~hit&baseline).sum(0).tolist())
    np.testing.assert_array_equal(records['clean_base'][:,0],s.read(ms.SOURCE/'boq.json')['outcomes'])
    out = Path('logs/chapter3_c_half_style_v1')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'outcomes.npz',order=order.cpu().numpy(),places=pool.numpy(),**records)
    s.write(out/'summary.json',results)
    print(results,flush=True)

if __name__=='__main__':
    main()
