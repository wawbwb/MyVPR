"""Frozen top-two branch opinions, with a training-domain-only margin threshold."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_dropblock_branch as branch
from scripts import chapter3_c_depth_residual_factorial as d

s = branch.s
OUT = Path('logs/chapter3_c_branch_top_two_v1')


def candidates(values,q,g,truth):
    db = torch.from_numpy(values[g]).cuda()
    pairs,gaps = [],[]
    for start in range(0,len(q),64):
        v,idx = (torch.from_numpy(values[q[start:start+64]]).cuda() @ db.T).topk(2)
        pairs.extend(idx.cpu().numpy())
        gaps.extend((v[:,0]-v[:,1]).tolist())
    ids = np.array(pairs)
    valid = np.stack([np.isin(row,gt) for row,gt in zip(ids,truth)])
    return g[ids],np.array(gaps),valid


def report(tag,q,pairs,gaps,valid,vec,threshold):
    low = gaps<=threshold
    rec = dict(query=q,pair=pairs,gap=gaps,valid=valid)
    summary = dict(queries=len(q),small=int(low.sum()),base=int(valid[:,0].sum()))
    for name,x in vec.items():
        scores = ((x[pairs[:,1]]-x[pairs[:,0]])*x[q]).sum(1).cpu().numpy()
        rec[name] = scores
        summary[name] = {}
        for rule,swap in [('branch',scores>0),('fusion',.1*scores>.9*gaps)]:
            summary[name][rule] = {}
            for part,mask in [('small',low),('other',~low)]:
                use = mask&swap
                summary[name][rule][part] = dict(swaps=int(use.sum()),fixed=int((use&~valid[:,0]&valid[:,1]).sum()),lost=int((use&valid[:,0]&~valid[:,1]).sum()))
    np.savez_compressed(OUT/f'{tag}.npz',**rec)
    print(tag,summary,flush=True)
    return summary


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    head = nn.Sequential(nn.Conv2d(768,64,1),nn.GELU(),nn.Conv2d(64,64,3,padding=1,groups=64),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,256))
    heads = nn.ModuleDict({k:copy.deepcopy(head) for k in ('plain','drop')}).cuda().eval()
    heads.load_state_dict(torch.load(branch.OUT/'heads.pt',weights_only=True))
    args = s.rules.settings(True)
    model = s.intervention.build(args,torch.device('cuda')).eval()
    path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(d.OUT/'contract.json')['bank']
    bank = torch.load(path,mmap=True,weights_only=True)
    trained = set(sum(s.read(branch.anchor.OUT/'contract.json')['schedule'],[]))
    labels = {int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    places = np.array(sorted(p for p,label in labels.items() if label not in trained))
    assert len(places)>512
    q,g = places*4,places*4+3
    pair,gap,valid = candidates(bank['values'].numpy(),q,g,[[i] for i in range(len(q))])
    split = np.random.default_rng(42).permutation(len(q))
    cal,test = np.array_split(split,2)
    threshold = float(np.quantile(gap[cal],.1))
    summary = dict(train_schedule_places=len(trained),threshold=threshold,calibration=len(cal))
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    needed = np.unique(np.r_[q[test],pair[test].flatten()])
    vec = {k:torch.empty(len(bank['values']),256,device='cuda') for k in heads}
    groups = np.unique(needed//4)
    for place,(imgs,_,meta) in zip(groups,d.loader(torch.from_numpy(groups),ds,labels)):
        ids = needed[needed//4==place]
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],atol=0,rtol=0)
        x = branch.anchor.enhanced(model,imgs[0,ids%4].cuda())
        torch.testing.assert_close(model.readout(x).cpu(),bank['values'][ids],rtol=.001,atol=.00003)
        for k,h in heads.items():
            vec[k][ids] = F.normalize(h(x))
    summary['held'] = report('held',q[test],pair[test],gap[test],valid[test],vec,threshold)
    for ds,(tag,values,q,g,truth,archived,_) in zip(s.retrieval.benchmark_datasets(322),branch.graph.public_banks()):
        pair,gap,valid = candidates(values,q,g,truth)
        assert valid[:,0].tolist()==archived
        needed = np.unique(np.r_[q,pair.flatten()])
        vec = {k:torch.empty(len(ds),256,device='cuda') for k in heads}
        for images,rows in DataLoader(Subset(ds,needed.tolist()),batch_size=4,num_workers=4):
            x = branch.anchor.enhanced(model,images.cuda())
            for k,h in heads.items():
                vec[k][rows.cuda()] = F.normalize(h(x))
        summary[tag] = report(tag,q,pair,gap,valid,vec,threshold)
    s.write(OUT/'summary.json',summary)

if __name__=='__main__':
    main()
