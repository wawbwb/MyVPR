"""Fixed-pair local displacement consistency with shuffled match endpoints."""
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
    previous = np.load('logs/chapter3_c_preboq_mutual_audit_v1/pairs.npz')
    triples = torch.from_numpy(previous['triples'])
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()
    cap = d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    rows = torch.unique(triples)
    places = torch.unique(rows//4)
    feats = {}
    for place,(imgs,_,meta) in zip(places.tolist(),d.loader(places,ds,labels)):
        views = rows[rows//4==place]%4
        ids = views+4*place
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],rtol=0,atol=0)
        _,last = cap(imgs[0,views].cuda())
        _,_,raw = model.neck((last,last,last))
        b = s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
        feature = (last+b).contiguous()
        torch.testing.assert_close(model.readout(feature).cpu(),bank['values'][ids],rtol=.001,atol=.00003)
        h,w = feature.shape[-2:]
        tokens = F.normalize(feature.flatten(2).transpose(1,2),dim=-1)
        for row,x in zip(ids.tolist(),tokens.cpu()):
            feats[row] = x
    cap.close()
    loc = torch.arange(h*w,device='cuda')
    xy = torch.stack((loc%w,loc//w),1).float()
    rng = torch.Generator(device='cuda').manual_seed(20261121)
    permutations = 199
    def measure(q,r,expected):
        sim = q @ r.T
        dest = sim.argmax(1)
        matched = loc[sim.argmax(0)[dest]==loc]
        assert len(matched)==expected
        a,b = xy[matched],xy[dest[matched]]
        left,right = torch.triu_indices(len(a),len(a),offset=1,device='cuda')
        disp = a[right]-a[left]
        local = disp.abs().amax(1)<=3
        left,right = left[local],right[local]
        assert len(left)>0
        unit = F.normalize(disp[local],dim=-1)
        perm = torch.rand((permutations,len(b)),generator=rng,device='cuda').argsort(1)
        coords = torch.cat((b[None],b[perm]))
        direction = F.normalize(coords[:,right]-coords[:,left],dim=-1)
        return (unit*direction).sum(-1).mean(-1).cpu().numpy()
    scores = []
    for i,(q,p,n) in enumerate(triples.tolist()):
        query = feats[q].cuda()
        scores.append([measure(query,feats[row].cuda(),previous['local'][i,j,0]) for j,row in enumerate((p,n))])
    scores = np.array(scores)
    delta = scores[:,0]-scores[:,1]
    summary = dict(permutations=permutations,radius=3)
    for name,mask in [('near',previous['is_case']),('correct',~previous['is_case'])]:
        gaps = delta[mask]
        wins = (gaps>0).sum(0)
        summary[name] = dict(wins=int(wins[0]),losses=int((gaps[:,0]<0).sum()),ties=int((gaps[:,0]==0).sum()),
                             true_mean_gap=float(gaps[:,0].mean()),shuffle_mean_wins=float(wins[1:].mean()),
                             shuffle_interval=np.quantile(wins[1:],[.025,.975]).tolist())
    out = Path('logs/chapter3_c_preboq_layout_v1')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'pairs.npz',triples=triples.numpy(),is_case=previous['is_case'],scores=scores)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
