"""Development-only, label-assisted residual steering with a frozen A+B gallery."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_appearance_msls as msls

s = msls.shared
OUT = Path('logs/chapter3_c_residual_steering_msls_v1')


def evaluate(desc, bank, positive, target, rival):
    scores = (desc @ bank.T)[0]
    best = scores[positive].max()
    return dict(rank=int((scores > best).sum()) + 1,
                margin=float(scores[target] - scores[rival]))


def probe(model, last, residual, bank, positive, target, rival, shared, noise):
    length = residual.norm(dim=1, keepdim=True)
    unit = F.normalize(residual, dim=1)
    shape = unit[:, :, :1, :1] if shared else unit
    offset = torch.zeros_like(shape, requires_grad=True)
    optimizer = torch.optim.Adam([offset], lr=0.01)
    rows = {}
    for step in range(17):
        direction = F.normalize(unit + offset, dim=1)
        desc = model.readout((last + length * direction).contiguous())
        if step in (0, 1, 4, 16):
            with torch.no_grad():
                row = evaluate(desc, bank, positive, target, rival)
                cosine = (direction * unit).sum(1, keepdim=True).clamp(-1, 1)
                tangent = F.normalize(noise - (noise * unit).sum(1, keepdim=True) * unit, dim=1)
                random = cosine * unit + (1 - cosine.square()).clamp_min(0).sqrt() * tangent
                control = model.readout((last + length * random).contiguous())
                row['random'] = evaluate(control, bank, positive, target, rival)
                row['length_error'] = float(((length * direction).norm(dim=1,keepdim=True) - length).abs().div(length.clamp_min(1e-12)).max())
                assert row['length_error'] < 1e-5
                rows[step] = row
        if step < 16:
            optimizer.zero_grad()
            loss = (desc * (bank[rival] - bank[target])).sum()
            offset.grad, = torch.autograd.grad(loss, offset)
            optimizer.step()
    return rows


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 2500 * 1024**2
    torch.cuda.set_per_process_memory_fraction(.095)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = s.retrieval.benchmark_datasets(322)[0]
    assert s.verify(msls.SOURCE)['data'] == s.retrieval.metadata(ds)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)), source=s.sha(msls.SOURCE/'completed.json'),
                             steps=16,lr=.01,scope='all baseline top-1 failures; fixed baseline best positive and rival'),True)
    base = np.empty((len(ds),12288),np.float32)
    assert s.retrieval.load_shards(msls.SOURCE/'boq',len(ds),base) == len(ds)
    bank = torch.from_numpy(base[:ds.num_references]).cuda()
    archived = np.asarray(s.read(msls.SOURCE/'boq.json')['outcomes'])
    model = s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval().requires_grad_(False)
    cases = []
    for q in np.flatnonzero(~archived.astype(bool)).tolist():
        image, idx = ds[ds.num_references+q]
        assert int(idx) == ds.num_references+q
        positive = torch.as_tensor(ds.ground_truth[q],device='cuda',dtype=torch.long)
        with torch.no_grad():
            layers = s.selected_features(model,image[None].cuda())
            last = layers[-1]
            _,_,raw = model.neck(layers)
            residual = s.budget.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
            desc = model.readout((last+residual).contiguous())
            torch.testing.assert_close(desc.cpu()[0],torch.from_numpy(base[idx]),rtol=.001,atol=3e-5)
            scores = (desc @ bank.T)[0]
            target = int(positive[scores[positive].argmax()])
            rival = int(scores.argmax())
            baseline = evaluate(desc,bank,positive,target,rival)
            assert baseline['rank'] > 1
            noise = torch.randn(last.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(42+q))
        case = dict(q=q,target=target,rival=rival,baseline=baseline)
        for name in ('channel','patch'):
            case[name] = probe(model,last,residual,bank,positive,target,rival,name=='channel',noise)
        cases.append(case)
        if len(cases)%10 == 0:
            print('queries',len(cases),flush=True)
    summary = {}
    for name in ('channel','patch'):
        summary[name] = {}
        for step in (1,4,16):
            rows = [c[name][step] for c in cases]
            summary[name][step] = dict(pair=sum(r['margin']>0 for r in rows),
                                       top1=sum(r['rank']==1 for r in rows),
                                       random_top1=sum(r['random']['rank']==1 for r in rows))
    s.write(OUT/'cases.json',cases)
    s.write(OUT/'summary.json',dict(failures=len(cases),results=summary))
    s.seal(OUT)
    s.verify(OUT)
    print(summary,flush=True)


if __name__ == '__main__':
    main()
