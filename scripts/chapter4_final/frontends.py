from eval_common import OUT, ROOT, BASE, np, torch, F, get_matching_probs, salad_model
import sys

sys.path.insert(0, str(ROOT))
from src.stage2_rerank import foreground_prior
from src.chapter3_final import install_scdn
from src.chapter3_final.modules import assemble, whiten

FRONTS = ('Ch3_Final', 'Base_FP16')
CH3 = OUT.parent / 'salad_fp16_innov1_v2_stage25_scdn_dicw' / 's25_scdn_bcd_dicw'
ARCHIVE = {
    'Ch3_Final': CH3 / 'preds',
    'Base_FP16': OUT.parent / 'salad_fp16_diag_v1' / 'baseline_preds',
}
EXPECTED = {'Ch3_Final': (6281, 678, 2285), 'Base_FP16': (6282, 682, 2019)}
SETS = ('pitts30k-test', 'msls-val', 'nordland-salad')
ARMS = {'P0_c3': ('Ch3_Final', 'r1'), 'R1_c3': ('Ch3_Final', 'r1'),
        'R2_c3': ('Ch3_Final', 'r2'), 'R3_c3': ('Ch3_Final', 'r3'),
        'P0_base': ('Base_FP16', 'r1'), 'R3_base': ('Base_FP16', 'r3'),
        'R3_res_flow': ('Ch3_Final','r3'), 'R3_res_scale_flow': ('Ch3_Final','r3'),
        'R3_scale_flow': ('Ch3_Final','r3'), 'R3_res_scale_flow_base': ('Base_FP16','r3')}


def load_front(name):
    if name == 'Base_FP16':
        model = salad_model('retrain')
    else:
        assert name == 'Ch3_Final'
        model = salad_model(None)
        install_scdn(model)
        model.load_state_dict(torch.load(CH3 / 'epoch4_final.pt', map_location='cpu'), strict=True)
        assert not hasattr(model.backbone, 'artifact_registers')
    return model.requires_grad_(False).float().cuda().eval()


def extract(model, images, name, coarse=False):
    patches, cls = model.backbone(images)
    agg = model.aggregator
    # Score is the entire archived branch, including SCDN on Ch3_Final.
    probability = get_matching_probs(agg.score(patches).flatten(2), agg.dust_bin, 3).exp()
    foreground, prior = foreground_prior(probability[:, -1])
    descriptor = None
    if coarse:
        local = agg.cluster_features(patches).flatten(2)
        units = F.normalize((local.unsqueeze(2) * probability[:, :-1].unsqueeze(1)).sum(-1), dim=1)
        if name == 'Ch3_Final':
            units = whiten(units.transpose(1, 2)).transpose(1, 2).to(units.dtype)
        descriptor = assemble(agg.token_features(cls), units)
    raw = F.normalize(patches.flatten(2).transpose(1, 2).float(), dim=-1).half()
    return raw, prior, descriptor


def archived(name, dataset, ds):
    import json
    folder = ARCHIVE[name]
    manifest = json.loads((folder / f'{dataset}_manifest.json').read_text())
    assert manifest['reference_paths'] == ds['refs'] and manifest['query_paths'] == ds['queries']
    q = len(ds['queries'])
    with np.load(folder / f'{dataset}.npz') as saved:
        data = {key: saved[key] for key in saved.files}
    assert np.array_equal(data['query_indices'], np.arange(q))
    assert np.array_equal(data['gt_offsets'], np.r_[0, np.cumsum([len(gt) for gt in ds['gt']])])
    assert np.array_equal(data['gt_indices'], np.concatenate(ds['gt']))
    assert data['top20_indices'].shape == (q, 20)
    assert data['top20_indices'].min() >= 0 and data['top20_indices'].max() < len(ds['refs'])
    assert int(data['hit_at_1'].sum()) == EXPECTED[name][SETS.index(dataset)]
    return data
