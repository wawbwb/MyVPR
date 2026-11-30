"""Cross-view stability among four shared-sensitive regions, with held-out reference view."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d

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
    cap = d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    previous = s.read(Path('logs/chapter3_c_shared_region_occlusion_v1/observations.json'))
    places = torch.tensor(sorted({o['row']//4 for o in previous}))
    features = {}
    for place,(imgs,_,meta) in zip(places.tolist(),d.loader(places,ds,labels)):
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],atol=0,rtol=0)
        _,last = cap(imgs[0,:3].cuda())
        _,_,raw = model.neck((last,last,last))
        f = last+s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
        torch.testing.assert_close(model.readout(f.contiguous()).cpu(),bank['values'][4*place:4*place+3],rtol=.001,atol=.00003)
        h,w = f.shape[-2:]
        features[place] = F.normalize(f.flatten(2).transpose(1,2),dim=-1).cpu()
    cap.close()
    other = dict(zip(places.tolist(),places.roll(1).tolist()))
    records = []
    for obs in previous:
        place,view = divmod(obs['row'],4)
        order = torch.tensor(obs['impact'],device='cuda').argsort(1,descending=True).argsort(1)
        candidates = (32*order.max(0).values+order.sum(0)).argsort(stable=True)[:4]
        assert int(candidates[0])==obs['chosen']
        q = features[place][view].cuda()
        result = {}
        for name,p in [('same',place),('wrong',other[place])]:
            targets = features[p][[j for j in range(3) if j!=view]].cuda()
            repeat = (q @ targets.transpose(1,2)).amax(2).mean(0).reshape(h,w)
            regional = F.avg_pool2d(repeat[None,None],(h//4,w//4)).flatten()
            for rule,index in [('unstable',regional[candidates].argmin()),('stable',regional[candidates].argmax())]:
                region = int(candidates[index])
                result[name+'_'+rule] = dict(region=region,rank=obs['rank'][region+1],shift=obs['gap'][region+1]-obs['gap'][0])
        records.append(dict(row=obs['row'],group=obs['group'],candidates=candidates.tolist(),arms=result))
    summary = {}
    for group in sorted({r['group'] for r in records}):
        group_rows = [r for r in records if r['group']==group]
        summary[group] = {arm:dict(correct=sum(r['arms'][arm]['rank']==1 for r in group_rows),
                            shift=float(np.mean([r['arms'][arm]['shift'] for r in group_rows]))) for arm in records[0]['arms']}
    out = Path('logs/chapter3_c_shared_region_stability_v1')
    out.mkdir(exist_ok=True)
    s.write(out/'observations.json',records)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
