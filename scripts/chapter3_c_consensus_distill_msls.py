"""Four-pair consensus supervision with single-pair and spatial shuffle controls."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_channel_interaction as trial
from scripts import chapter3_c_appearance_msls as msls

d, s = trial.d, trial.s
OUT = Path("logs/chapter3_c_consensus_distill_msls_v1")
ARMS = ('single', 'mean', 'shuffled')


def inputs(b, z, projection):
    direction = F.normalize(b, dim=1)
    compressed = (direction.permute(0,2,3,1) @ projection).permute(0,3,1,2)
    return torch.cat((z[:,96:], compressed * (768 ** .5)), dim=1)


def teacher(model, last, b, gap):
    unit = F.normalize(b, dim=1)
    length = b.norm(dim=1, keepdim=True)
    offset = torch.zeros_like(b, requires_grad=True)
    opt = torch.optim.Adam([offset], lr=.01)
    for _ in range(4):
        delta = length * F.normalize(unit + offset, dim=1)
        desc = model.readout((last+delta).contiguous())
        opt.zero_grad()
        offset.grad, = torch.autograd.grad(-(desc * gap).sum(), offset)
        opt.step()
    return (F.normalize(unit + offset.detach(), dim=1) - unit).detach()


def fit(heads, model, rows, train, bank, projection):
    rng = np.random.default_rng(42)
    views = bank['values'][train[:,None]*4+torch.arange(4)].cuda()
    centers = F.normalize(views.mean(1))
    similarity = centers @ centers.T
    similarity.fill_diagonal_(-torch.inf)
    hard = similarity.topk(10).indices.cpu().numpy()
    opt = torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    shuffle_rng = torch.Generator(device='cuda').manual_seed(123)
    target_rng = np.random.default_rng(7021)
    trace = []
    for step in range(d.STEPS):
        anchor = rng.choice(len(train),4,replace=False)
        ix = np.unique(np.r_[anchor,[rng.choice(hard[i]) for i in anchor]])
        pairs = np.stack([rng.choice(4,2,replace=False) for _ in ix])
        places = np.tile(ix,2)
        chosen = pairs.T.flatten()
        last,b,z = d.gather(rows,places,chosen)
        data = inputs(b,z,projection)
        # Closest training reference from any other place; paired positive from same place.
        with torch.no_grad():
            reference = views[places,chosen]
            sim = (reference @ views.flatten(0,1).T).view(len(places),len(train),4)
            sim[torch.arange(len(places)),places] = -torch.inf
            scores, view_ids = sim.max(dim=2)
            rivals = scores.topk(2).indices
            negatives = views[rivals,view_ids.gather(1,rivals)]
            others = np.array([target_rng.choice(np.delete(np.arange(4),q),2,replace=False) for q in chosen])
            positives = views[places[:,None],others]
        chunks = list(zip(last.split(2),b.split(2),data.split(2)))
        selected = target_rng.integers(4,size=len(places))
        targets = torch.zeros_like(b)
        single = torch.empty_like(b)
        for i in range(4):
            gaps = positives[:,i//2] - negatives[:,i%2]
            update = torch.cat([teacher(model,l,r,g) for (l,r,_),g in zip(chunks,gaps.split(2))])
            targets.add_(update,alpha=.25)
            mask = torch.as_tensor(selected==i,device='cuda')
            single[mask] = update[mask]
        del update
        flat = targets.flatten(2)
        permutation = torch.rand((len(flat),1,flat.size(2)),device='cuda',generator=shuffle_rng).argsort(2)
        shuffled = flat.gather(2,permutation.expand_as(flat)).view_as(targets)
        supervision = dict(single=single,mean=targets,shuffled=shuffled)
        opt.zero_grad(set_to_none=True)
        losses = {}
        for name,h in heads.items():
            with torch.no_grad():
                desc = torch.cat([trial.predicted.forward(h,model,*chunk)[0] for chunk in chunks])
            desc.requires_grad_()
            q,r = desc.chunk(2)
            labels = torch.arange(len(q),device='cuda')
            logits = q @ r.T / .05
            retrieval = .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))
            grad, = torch.autograd.grad(retrieval,desc)
            aux = 0.
            for (l,b0,x),g,target in zip(chunks,grad.split(2),supervision[name].split(2)):
                desc,delta = trial.predicted.forward(h,model,l,b0,x)
                loss = (desc*g).sum()
                shift = F.normalize(delta,dim=1) - F.normalize(b0,dim=1)
                error = (shift-target).square().sum(1).mean()*len(l)/len(last)
                loss = loss + error
                aux += float(error.detach())
                loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
            losses[name] = [float(retrieval.detach()),aux]
        opt.step()
        if step in (0,63,127,191,255):
            trace.append([step+1,losses])
            print('step',trace[-1],flush=True)
    return trace


def main():
    os.chdir(ROOT)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.08)
    assert torch.cuda.mem_get_info()[0] > 2500 * 1024**2
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = msls.shared.retrieval.benchmark_datasets(322)[0]
    metadata = msls.shared.retrieval.metadata(dataset)
    assert msls.shared.verify(msls.SOURCE)["data"] == metadata
    for source in (d.OUT, trial.OUT):
        s.verify(source)
    s.open_contract(OUT, dict(code=s.code_hash(Path(__file__)), source=s.sha(trial.OUT/'completed.json'),
                        data=metadata, arms=list(ARMS),teacher_steps=4,aux_weight=1, steps=d.STEPS, sampling_seed=42), True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    args = s.rules.settings(True)
    model = s.intervention.build(args, torch.device('cuda')).eval().requires_grad_(False)
    cap = d.prev.LayerCapture(model.visual.backbone, (8,10,12))
    proj = torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    torch.manual_seed(42)
    base = d.init()['direct']
    base[0] = torch.nn.Conv2d(288,64,1).cuda()
    heads = torch.nn.ModuleDict({k:copy.deepcopy(base) for k in ARMS})
    weights = OUT/'new_heads.pt'
    if not weights.exists():
        path = d.prev.prior.metric.OUT/'training_bank.pt'
        assert s.sha(path) == s.read(d.OUT/'contract.json')['bank']
        bank = torch.load(path, mmap=True, weights_only=True)
        pool = torch.unique(torch.cat(bank['batches'][:64])//4)
        train = pool[np.random.default_rng(42).permutation(len(pool))[:int(.6*len(pool))]]
        schedule = s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
        labels = {int(r)//4:l for batch, ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
        ds = d.head.freq.audit.MatchedPlaces(d.prev.dataset(args), s.read(args.cache/'contract.json')['train_indices'],99)
        rows = []
        for p,(images,_,meta) in zip(train.tolist(),d.loader(train,ds,labels)):
            torch.testing.assert_close(meta['coordinates'][0], bank['coords'][p*4:p*4+4], atol=0,rtol=0)
            rows.append(tuple(v.cpu() for v in d.features(images[0].cuda(),cap,model,proj)))
        trace = fit(heads,model,rows,train,bank,proj)
        s.write(OUT/'training_trace.json', trace)
        s.readout.atomic_save(weights,heads.state_dict())
        del rows, bank
    heads.load_state_dict(torch.load(weights,weights_only=True))
    heads.eval()
    names = ['AB', *heads.keys()]
    with torch.no_grad():
        for batch,(images,ids) in enumerate(DataLoader(dataset,batch_size=4,num_workers=2)):
            path = OUT/f'batch_{batch:04d}.pt'
            if path.exists():
                continue
            last,b,z = d.features(images.cuda(),cap,model,proj)
            desc = {'AB':model.readout((last+b).contiguous()).cpu()}
            for name,h in heads.items():
                desc[name] = trial.predicted.forward(h,model,last,b,inputs(b,z,proj))[0].cpu()
            s.readout.atomic_save(path,dict(ids=ids,desc=desc))
            if batch % 150 == 0:
                print('encoded',batch*4,len(dataset),flush=True)
    cap.close()
    hits = {}
    files = sorted(OUT.glob('batch_*.pt'))
    for name in names:
        values = torch.empty(len(dataset),12288)
        offset = 0
        for path in files:
            item = torch.load(path,mmap=True,weights_only=True)
            ids = item['ids']
            assert torch.equal(ids,torch.arange(offset,offset+len(ids)))
            values[ids] = item['desc'][name]
            offset += len(ids)
        assert offset == len(dataset)
        db = values[:dataset.num_references].cuda()
        predictions = torch.cat([(q.cuda()@db.T).topk(10).indices.cpu() for q in values[dataset.num_references:].split(32)]).numpy()
        hits[name] = np.array([[np.isin(row[:k],gt).any() for k in (1,10)] for row,gt in zip(predictions,dataset.ground_truth)])
        del db
        if name == 'AB':
            frozen_refs = values[:dataset.num_references]
        else:
            frozen_db = frozen_refs.cuda()
            pred = torch.cat([(q.cuda()@frozen_db.T).topk(10).indices.cpu() for q in values[dataset.num_references:].split(32)]).numpy()
            del frozen_db
            hits[name+'_query_only'] = np.array([[np.isin(row[:k],gt).any() for k in (1,10)] for row,gt in zip(pred,dataset.ground_truth)])
        del values
    assert hits['AB'][:,0].tolist() == s.read(msls.SOURCE/'boq.json')['outcomes']
    rows = {}
    for name,h in hits.items():
        rows[name] = {'correct':h.sum(0).tolist()}
        for ref in ('AB','single'+('_query_only' if name.endswith('_query_only') else ''),'shuffled'+('_query_only' if name.endswith('_query_only') else '')):
            rows[name][ref] = dict(fixed=(h & ~hits[ref]).sum(0).tolist(),lost=(~h & hits[ref]).sum(0).tolist())
    report = dict(queries=len(hits['AB']),references=dataset.num_references,k=[1,10],results=rows)
    np.savez_compressed(OUT/'hits.npz', **hits)
    s.write(OUT/'summary.json',report)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__ == '__main__':
    main()
