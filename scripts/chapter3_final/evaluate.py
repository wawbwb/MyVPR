import sys
import numpy as np

from eval_common import (BASE, OUT, loader, salad_model, sets, status,
                         torch, write_json, get_matching_probs)
import predictions
from torch.nn import functional as F
from mechanisms import ARMS, DELTA, configure_arm, off_diagonal_cosines, pooled, scdn_layers, whiten

ARCHIVED_PREDS = {
    'baseline': OUT.parent / 'salad_fp16_diag_v1' / 'baseline_preds',
    'arm2_scdn': OUT.parent / 'salad_fp16_innov1_v2' / 'arm2_scdn' / 'preds',
    's25_scdn_bcd': OUT.parent / 'salad_fp16_innov1_v2_stage25' / 's25_scdn_bcd' / 'preds',
    's25_aarm_bcd_dicw': OUT.parent / 'salad_fp16_innov1_v2_stage25' / 's25_aarm_bcd_dicw' / 'preds',
    's2_scdn_aarm_dicw': OUT.parent / 'salad_fp16_innov1_v2_stage2' / 's2_scdn_aarm_dicw' / 'preds',
}

def load_model(name):
    model = salad_model(None)
    configure_arm(model, name)
    record = torch.load(OUT / name / 'epoch4_final.pt', map_location='cpu')
    model.load_state_dict(record, strict=True)
    return model.float().requires_grad_(False).eval().cuda()


def assert_alignment(datasets):
    import json
    expected = {'pitts30k-test': 6282, 'msls-val': 682, 'nordland-salad': 2019}
    for name, dataset in datasets.items():
        offsets = np.r_[0, np.cumsum([len(g) for g in dataset['gt']])]
        gt = np.concatenate(dataset['gt'])
        for model, folder in ARCHIVED_PREDS.items():
            manifest = json.loads((folder / f'{name}_manifest.json').read_text())
            assert manifest['reference_paths'] == dataset['refs']
            assert manifest['query_paths'] == dataset['queries']
            with np.load(folder / f'{name}.npz') as old:
                assert np.array_equal(old['query_indices'], np.arange(len(dataset['queries'])))
                assert np.array_equal(old['gt_offsets'], offsets)
                assert np.array_equal(old['gt_indices'], gt)
                if model == 'baseline':
                    assert int(old['hit_at_1'].sum()) == expected[name]


def geometry(unit, suffix=''):
    cos = off_diagonal_cosines(unit)
    return {'cosine' + suffix: cos.mean(1),
            'cosine_squared' + suffix: cos.square().mean(1),
            'above_delta' + suffix: (cos.abs() > DELTA).float().mean(1)}


@torch.inference_mode()
def diagnostics(model, datasets, name):
    layers = scdn_layers(model)
    for layer in layers:
        layer.collect = True
    results = {}
    try:
        with torch.autocast('cuda', enabled=False):
            for key, dataset in datasets.items():
                status('query_diagnostics', arm=name, dataset=key)
                per_image = {}
                for images, ids in loader(dataset['queries']):
                    ft = model.backbone(images.cuda(non_blocking=True))
                    _, raw = pooled(model.aggregator, ft, get_matching_probs)
                    unit = F.normalize(raw.float(), dim=1).transpose(1, 2)
                    values = geometry(unit)
                    values.update(geometry(whiten(unit), '_white'))
                    for branch, layer in zip(('cluster', 'score'), layers):
                        values[f'{branch}_style_gate'] = layer.telemetry[:, 0]
                        values[f'{branch}_content_gate'] = layer.telemetry[:, 1]
                    for field, data in values.items():
                        assert torch.isfinite(data).all()
                        if field not in per_image:
                            per_image[field] = np.empty(len(dataset['queries']), dtype=np.float32)
                        per_image[field][ids.numpy()] = data.cpu().numpy()
                dest = OUT / name
                np.savez_compressed(dest / f'{key}_query_geometry.npz', **per_image)
                result = {k: float(v.mean(dtype=np.float64)) for k,v in per_image.items()}
                results[key] = result
    finally:
        for layer in layers:
            layer.collect = False
    return results


@torch.inference_mode()
def latency(model, image):
    image = image.cuda()
    with torch.autocast('cuda', enabled=False):
        for _ in range(50):
            model(image)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(200)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in starts]
        for a, b in zip(starts, ends):
            a.record()
            model(image)
            b.record()
        torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in zip(starts, ends)]
    return dict(median_ms=float(np.median(times)), mean_ms=float(np.mean(times)),
                p95_ms=float(np.percentile(times, 95)), warmups=50, samples=len(times))


def main():
    name = sys.argv[1]
    assert name in ARMS
    dest = OUT / name
    if (dest / 'eval_summary.json').exists():
        return
    dest.mkdir(exist_ok=True)
    datasets = sets()
    assert_alignment(datasets)
    model = load_model(name)
    assert not model.training
    predictions.OUT = dest
    predictions.status = lambda phase, **kw: status(phase, arm=name, **kw)
    with torch.autocast('cuda', enabled=False):
        predictions.predict_all(model, datasets)
    results = diagnostics(model, datasets, name)
    image = next(iter(loader(datasets['pitts30k-test']['queries'][:1])))[0]
    summary = dict(diagnostics=results, latency=latency(model, image))
    write_json(dest / 'eval_summary.json', summary)
    status('eval_complete', arm=name)


if __name__ == '__main__':
    main()
