"""Evaluate fixed regional B and the five frozen mid-layer C heads on Pitts test."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_mid_symmetric as symmetric
from scripts import chapter3_c_selector_replication as replication
from src.dataloaders.valid.pittsburgh import PittsburghDataset

m = symmetric.m
s, d, region = m.s, m.d, m.region
OUT = Path('logs/chapter3_c_mid_test_transfer_v1')


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == s.budget.GPU
    assert torch.cuda.mem_get_info()[0] > 3000 * 1024**2
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    ds = PittsburghDataset(Path('datasets/pitts30k-test'), replication.old.res.input_transform(322))
    q = np.arange(ds.num_references, len(ds))
    g = np.arange(ds.num_references)
    base = np.empty((len(ds), 12288), dtype=np.float32)
    x = torch.empty(len(ds), 96, 4, 4)
    model = s.intervention.build(s.rules.settings(True), torch.device('cuda')).eval()
    fitted = region.predictor.load_head().cuda().eval()
    cap = d.prev.LayerCapture(model.visual.backbone, (8, 10, 12))
    proj = torch.linalg.qr(torch.randn(768, 96, generator=torch.Generator().manual_seed(2381))).Q.cuda()
    for i, (images, ids) in enumerate(DataLoader(ds, batch_size=4, num_workers=4)):
        images = images.cuda()
        maps, last = cap(images)
        mid = F.layer_norm(maps[10].permute(0, 2, 3, 1), (768,)) @ proj
        x[ids] = F.adaptive_avg_pool2d(mid.permute(0, 3, 1, 2), (4, 4)).cpu()
        _, _, raw = model.neck((last, last, last))
        pred = fitted(region.predictor.regional_features(last)).squeeze(-1)
        w = region.predictor.multipliers(last[:, :1], raw.norm(dim=1, keepdim=True).cpu(), pred.cpu(), ids.tolist())[1].cuda()
        delta = s.budget.allocate(last * (1 - 4e-6), raw, w)
        base[ids.numpy()] = model.readout((last + delta).contiguous()).cpu().numpy()
        if i % 500 == 0:
            official = region.encode(model, fitted, images, ids.tolist())[1]
            np.testing.assert_allclose(base[ids.numpy()], official, rtol=.001, atol=3e-5)
            print('encoded', int(ids[-1])+1, '/', len(ds), flush=True)
    cap.close()
    del model, fitted, cap
    heads = m.build_heads(12288)
    heads.load_state_dict(torch.load('logs/chapter3_c_mid_regional_fit_v1/heads.pt', weights_only=True))
    pred = m.evaluate(heads, x[q], base, q, g, ds.ground_truth)
    result = {'query_' + k: v for k, v in pred.items()}
    result.update({'both_' + k: v for k, v in symmetric.evaluate(x, base, q, g, ds.ground_truth, heads).items()})
    db = torch.from_numpy(base[g]).cuda()
    hits = []
    for offset in range(0, len(q), 48):
        rows = (torch.from_numpy(base[q[offset:offset+48]]).cuda() @ db.T).topk(10).indices.cpu().numpy()
        for row, gt in zip(rows, ds.ground_truth[offset:offset+len(rows)]):
            hits.append([np.isin(row[:k], gt).any() for k in (1, 10)])
    result['base'] = np.array(hits)
    np.savez_compressed(OUT/'test_hits.npz', **result)
    summary = {k: v.sum(0).tolist() for k, v in result.items()}
    s.write(OUT/'summary.json', summary)
    print('queries', len(q), summary, flush=True)


if __name__ == '__main__':
    main()
