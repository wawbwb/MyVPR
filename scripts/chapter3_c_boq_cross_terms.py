"""Exact two-block BoQ similarity decomposition and cross-term attenuation."""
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
    agg = model.visual.aggregator
    out = Path('logs/chapter3_c_boq_cross_terms_v1')
    out.mkdir(exist_ok=True)
    width = bank['values'].shape[1]
    blocks = [np.lib.format.open_memmap(out/f'block{k}.npy',mode='w+',dtype=np.float32,shape=(len(gallery)*4,width)) for k in (1,2)]
    bias = None if agg.fc.bias is None else agg.fc.bias*.5
    for i,(place,(imgs,_,meta)) in enumerate(zip(gallery.tolist(),d.loader(gallery,ds,labels))):
        sl = slice(place*4,place*4+4)
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][sl],rtol=0,atol=0)
        _,last = cap(imgs[0].cuda())
        _,_,raw = model.neck((last,last,last))
        enhanced = last+s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
        x = agg.proj_c(s.context.native_feature_layout(enhanced.contiguous()))
        x = agg.norm_input(x.flatten(2).transpose(1,2))
        x,a,_ = agg.boqs[0](x)
        _,b,_ = agg.boqs[1](x)
        size = a.shape[1]
        first = F.linear(a.transpose(1,2),agg.fc.weight[:,:size],bias).flatten(1)
        second = F.linear(b.transpose(1,2),agg.fc.weight[:,size:],bias).flatten(1)
        norm = (first+second).norm(dim=1,keepdim=True)
        torch.testing.assert_close(((first+second)/norm).cpu(),bank['values'][sl],rtol=.001,atol=.00003)
        for target,comp in zip(blocks,(first,second)):
            target[i*4:i*4+4] = (comp/norm).cpu().numpy()
        if (i+1)%700==0:
            print('places',i+1,flush=True)
    cap.close()
    refs = [torch.from_numpy(v[3::4].copy()).cuda() for v in blocks]
    archived = np.load('logs/chapter3_c_radial_direction_v1/ranks.npz')
    matched = np.load('logs/chapter3_c_preboq_mutual_audit_v1/pairs.npz')
    rec = {}
    summary = dict(gallery=len(gallery),bias_present=bias is not None)
    energies = sum(v.square().sum(1) for v in refs)
    crossnorm = 2*(refs[0]*refs[1]).sum(1)
    for name,places in [('main',test),('replicate',hold.sort().values)]:
        target = torch.searchsorted(gallery,places).repeat_interleave(3)
        ids = (target.view(-1,3)[:,0,None]*4+torch.arange(3)).flatten()
        actual = (places[:,None]*4+torch.arange(3)).flatten()
        ranks = {k:[] for k in ('base','half_cross','no_cross','first','second')}
        gaps = []
        rivals = []
        for start in range(0,len(ids),48):
            idx = ids[start:start+48]
            gt = target[start:start+48,None].cuda()
            a,b = [torch.from_numpy(v[idx.numpy()]).cuda() for v in blocks]
            aa,bb = a@refs[0].T,b@refs[1].T
            ab,ba = a@refs[1].T,b@refs[0].T
            base = aa+bb+ab+ba
            rival = base.clone()
            rival.scatter_(1,gt,-torch.inf)
            neg = rival.argmax(1,keepdim=True)
            rivals.extend(neg.flatten().tolist())
            gaps.extend(torch.cat([t.gather(1,gt)-t.gather(1,neg) for t in (aa,bb,ab,ba)],1).tolist())
            scores = dict(base=base,first=aa/(a.norm(dim=1)[:,None]*refs[0].norm(dim=1)),second=bb/(b.norm(dim=1)[:,None]*refs[1].norm(dim=1)))
            query_energy = a.square().sum(1)+b.square().sum(1)
            query_cross = 2*(a*b).sum(1)
            for key,k in [('half_cross',.5),('no_cross',0.)]:
                scores[key] = (aa+bb+k*(ab+ba))/((query_energy+k*query_cross).sqrt()[:,None]*(energies+k*crossnorm).sqrt())
            for key,v in scores.items():
                ranks[key].extend((1+(v>v.gather(1,gt)).sum(1)).tolist())
        base = np.array(ranks['base'])
        gaps = np.array(gaps)
        near = (base>1)&(base<=10)
        res = dict(queries=len(base),near=int(near.sum()),both_blocks_negative=int((near&(gaps[:,0]<0)&(gaps[:,1]<0)).sum()),within_sum_positive=int((near&(gaps[:,:2].sum(1)>0)).sum()))
        if name=='main':
            np.testing.assert_array_equal(actual,archived['query'])
            np.testing.assert_array_equal(base,archived['ab'])
            np.testing.assert_array_equal(rivals,archived['rival'])
            pos = np.searchsorted(actual.numpy(),matched['triples'][:,0])
            err = float(np.abs(gaps[pos].sum(1)-matched['base_gap']).max())
            assert err < 1e-5
            res['margin_error'] = err
        for key,rank in ranks.items():
            r = np.asarray(rank)
            res[key] = {str(k):[int((r<=k).sum()),int(((r<=k)&(base>k)).sum()),int(((r>k)&(base<=k)).sum())] for k in (1,10)}
            rec[name+'_'+key] = r
        rec[name+'_query'] = actual.numpy()
        rec[name+'_rival'] = np.array(rivals)
        rec[name+'_gaps'] = gaps
        summary[name] = res
    np.savez_compressed(out/'ranks.npz',**rec)
    s.write(out/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
