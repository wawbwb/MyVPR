"""Full-gallery equal-budget radial component intervention."""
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
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    pool = pool[np.random.default_rng(42).permutation(len(pool))]
    tr,hold = pool.tensor_split([int(.6*len(pool))])
    allp = torch.arange(len(bank['values'])//4)
    gallery = allp[~torch.isin(allp,tr)]
    test = gallery[~torch.isin(gallery,hold)]
    qids = (test[:,None]*4+torch.arange(3)).flatten()
    refids = gallery*4+3
    positive = torch.searchsorted(gallery,test).repeat_interleave(3)
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()
    cap = d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    names = ('ab','last','raw','half_radial','double_radial')
    out = Path('logs/chapter3_c_radial_direction_v1')
    out.mkdir(exist_ok=True)
    rows = torch.sort(torch.cat((qids,refids))).values
    summary = dict(query_places=len(test),queries=len(qids),gallery=len(gallery))
    max_error = 0.
    # Memory-map descriptor banks so host RAM need not hold all five simultaneously.
    banks = {k:np.lib.format.open_memmap(out/f'{k}.npy',mode='w+',dtype=np.float32,
             shape=(len(rows),bank['values'].shape[1])) for k in names}
    row_idx = {int(row):i for i,row in enumerate(rows.tolist())}
    tests = set(test.tolist())
    for i,(place,(imgs,_,meta)) in enumerate(zip(gallery.tolist(),d.loader(gallery,ds,labels))):
        views = [0,1,2,3] if place in tests else [3]
        ids = torch.tensor(views)+4*place
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][4*place:4*place+4],rtol=0,atol=0)
        _,last = cap(imgs[0,views].cuda())
        _,_,raw = model.neck((last,last,last))
        b = s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
        axis = F.normalize(last,dim=1)
        radial = axis*(axis*b).sum(1,keepdim=True)
        length = b.norm(dim=1,keepdim=True)
        maps = dict(ab=last+b,last=last,raw=last+raw)
        for name,factor in [('half_radial',.5),('double_radial',2.)]:
            rotated = length*F.normalize(b+(factor-1)*radial,dim=1)
            error = float(((rotated.norm(dim=1,keepdim=True)-length).abs()/length.clamp_min(1e-12)).max())
            max_error = max(max_error,error)
            assert error < 1e-5
            maps[name] = last+rotated
        idx = [row_idx[row] for row in ids.tolist()]
        for name,x in maps.items():
            desc = model.readout(x.contiguous()).cpu()
            if name=='ab':
                torch.testing.assert_close(desc,bank['values'][ids],rtol=.001,atol=.00003)
            banks[name][idx] = desc.numpy()
        if (i+1)%500==0:
            print('places',i+1,'/',len(gallery),flush=True)
    cap.close()
    truth = positive.cuda()
    rec = dict(query=qids.numpy(),target=positive.numpy(),gallery=gallery.numpy())
    summary['max_length_error'] = max_error
    for name,values in banks.items():
        refs = torch.from_numpy(values[torch.searchsorted(rows,refids).numpy()]).cuda()
        ranks, margins = [], []
        for offset,indices in enumerate(torch.searchsorted(rows,qids).split(64)):
            scores = torch.from_numpy(values[indices.numpy()]).cuda() @ refs.T
            gt = truth[offset*64:offset*64+len(indices),None]
            pos = scores.gather(1,gt)
            ranks.extend((1+(scores>pos).sum(1)).tolist())
            scores.scatter_(1,gt,-torch.inf)
            if name=='ab':
                margins.extend(scores.argmax(1).tolist())
            else:
                rival = torch.as_tensor(rec['rival'][offset*64:offset*64+len(indices)],device='cuda')
                margins.extend((pos[:,0]-scores.gather(1,rival[:,None])[:,0]).tolist())
        if name=='ab':
            rec['rival'] = np.array(margins)
        else:
            rec[name+'_pair_gap'] = np.array(margins)
        rec[name] = r = np.array(ranks)
        base = rec['ab']
        near = (base>1)&(base<=10)
        summary[name] = {str(k):dict(correct=int((r<=k).sum()),fixed=int(((r<=k)&(base>k)).sum()),
                         lost=int(((r>k)&(base<=k)).sum())) for k in [1,10]}
        if name!='ab':
            summary[name]['near_pair_wins'] = int((rec[name+'_pair_gap'][near]>0).sum())
        summary['near'] = int(near.sum())
    np.savez_compressed(out/'ranks.npz',**rec)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
