"""Training-only paired audit of cross-reference residual direction transfer."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_direction_distill_msls as run
d,s = run.d,run.s
OUT = Path('logs/chapter3_c_teacher_consistency_v1')


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500 * 1024**2
    torch.cuda.set_per_process_memory_fraction(.08)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = run.OUT/'new_heads.pt'
    bank_path = d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(bank_path) == s.read(d.OUT/'contract.json')['bank']
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),heads=s.sha(weights),
                    teacher_code=s.code_hash(Path(run.__file__)),seed=2027,places=128),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    bank = torch.load(bank_path,mmap=True,weights_only=True)
    pool = torch.unique(torch.cat(bank['batches'][:64])//4)
    train = pool[np.random.default_rng(42).permutation(len(pool))[:int(.6*len(pool))]]
    rng = np.random.default_rng(2027)
    selected = rng.choice(len(train),128,replace=False)
    views = bank['values'][train[:,None]*4+torch.arange(4)].cuda()
    args = s.rules.settings(True)
    schedule = s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels = {int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    model = s.intervention.build(args,torch.device('cuda')).eval().requires_grad_(False)
    capture = d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    projection = torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    head = d.init()['direct']
    head[0] = torch.nn.Conv2d(288,64,1).cuda()
    state = torch.load(weights,weights_only=True)
    head.load_state_dict({k[8:]:v for k,v in state.items() if k.startswith('teacher.')})
    head.eval()
    results = []
    for i,(images,_,meta) in zip(selected,d.loader(train[selected],ds,labels)):
        place = int(train[i])
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],atol=0,rtol=0)
        q,p0,p1,p2 = rng.permutation(4)
        with torch.no_grad():
            last,b,z = d.features(images[0,q:q+1].cuda(),capture,model,projection)
            unit = F.normalize(b,dim=1)
            length = b.norm(dim=1,keepdim=True)
            base = model.readout((last+b).contiguous())
            torch.testing.assert_close(base[0],views[i,q],rtol=.001,atol=.00003)
            scores = (base @ views.flatten(0,1).T).view(-1,4)
            scores[i] = -torch.inf
            best,vid = scores.max(1)
            ids = best.topk(3).indices
            neg = views[ids,vid[ids]]
            gaps = torch.stack([views[i,p] - neg[n] for p,n in ((p0,0),(p1,0),(p0,1),(p1,1),(p2,2))])
        shifts = [run.teacher(model,last,b,g[None]) for g in gaps]
        with torch.no_grad():
            def tangent(x):
                return F.normalize(x-(x*unit).sum(1,keepdim=True)*unit,dim=1)
            def cosine(a,b):
                return float((tangent(a)*tangent(b)).sum(1).mean())
            def gain(shift, gap):
                direction = F.normalize(unit+shift,dim=1)
                desc = model.readout((last+direction*length).contiguous())
                return float(((desc-base)*gap).sum())
            a,p,n,both,held = shifts
            _,delta = run.trial.predicted.forward(head,model,last,b,run.inputs(b,z,projection))
            learned = F.normalize(delta,dim=1)-unit
            avg = torch.stack(shifts[:4]).mean(0)
            row = dict(place=place,query=int(q),cos_positive=cosine(a,p),cos_negative=cosine(a,n),
                       cos_both=cosine(a,both),cos_held=cosine(a,held),
                       cos_consensus=cosine(avg,held),cos_student=cosine(learned,held),
                       own=gain(held,gaps[4]),single=gain(a,gaps[4]),
                       consensus=gain(avg,gaps[4]),student=gain(learned,gaps[4]))
            results.append(row)
    capture.close()
    summary = {}
    for key in results[0]:
        if key in ('place','query'):
            continue
        x = np.asarray([r[key] for r in results])
        summary[key] = dict(mean=float(x.mean()),median=float(np.median(x)),positive=int((x>0).sum()))
    differences = np.asarray([r['consensus']-r['single'] for r in results])
    boot = np.random.default_rng(17).choice(differences,(4000,len(results))).mean(1)
    summary['consensus_minus_single'] = dict(mean=float(differences.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
    s.write(OUT/'cases.json',results)
    s.write(OUT/'summary.json',summary)
    s.seal(OUT)
    s.verify(OUT)
    print(summary,flush=True)


if __name__ == '__main__':
    main()
