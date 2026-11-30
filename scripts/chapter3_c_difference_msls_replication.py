"""Replicate the frozen difference head against direct convolution on MSLS-val."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_channel_interaction as trial
from scripts import chapter3_c_appearance_msls as msls

d, s = trial.d, trial.s
OUT = Path("logs/chapter3_c_difference_msls_replication_v1")
SEEDS = (42, 43, 44)


def pair(seed):
    torch.manual_seed(seed)
    base = d.init()["direct"]
    projection = torch.nn.Conv2d(96, 64, 1, bias=False).cuda()
    return {"direct": base, "difference": trial.InteractionHead(base, projection, "difference")}


def restore(head, state, prefix):
    head.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})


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
                        data=metadata, seeds=list(SEEDS), steps=d.STEPS, sampling_seed=42), True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    args = s.rules.settings(True)
    model = s.intervention.build(args, torch.device('cuda')).eval()
    cap = d.prev.LayerCapture(model.visual.backbone, (8,10,12))
    proj = torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    heads = torch.nn.ModuleDict()
    for seed in SEEDS:
        for name, head in pair(seed).items():
            heads[f'{name}_{seed}'] = head
    restore(heads['direct_42'], torch.load(d.OUT/'heads.pt', weights_only=True)['state'], 'direct.')
    restore(heads['difference_42'], torch.load(trial.OUT/'heads.pt', weights_only=True), 'difference.')
    new = torch.nn.ModuleDict({k:h for k,h in heads.items() if not k.endswith('_42')})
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
        trace = trial.fit(new,model,rows,train,bank)
        s.write(OUT/'training_trace.json', trace)
        s.readout.atomic_save(weights,new.state_dict())
        del rows, bank
    new.load_state_dict(torch.load(weights,weights_only=True))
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
                desc[name] = trial.forward(name,h,model,last,b,z)[0].cpu()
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
        del db, values
    assert hits['AB'][:,0].tolist() == s.read(msls.SOURCE/'boq.json')['outcomes']
    rows = {}
    for seed in SEEDS:
        plain, diff = (hits[f'{name}_{seed}'] for name in ('direct','difference'))
        rows[str(seed)] = dict(plain=plain.sum(0).tolist(), difference=diff.sum(0).tolist(),
                               fixed=(diff & ~plain).sum(0).tolist(), lost=(plain & ~diff).sum(0).tolist())
    report = dict(queries=len(hits['AB']), references=dataset.num_references, AB=hits['AB'].sum(0).tolist(),
                  k=[1,10], seeds=rows)
    np.savez_compressed(OUT/'hits.npz', **hits)
    s.write(OUT/'summary.json',report)
    s.seal(OUT)
    s.verify(OUT)
    print(report,flush=True)


if __name__ == '__main__':
    main()
