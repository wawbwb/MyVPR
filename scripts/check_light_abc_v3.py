"""Native-grid bounds, baseline identity and both gate inequalities; no public data."""
import os
import sys
sys.dont_write_bytecode = True
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.light_abc_v2 import LightABCV2, SSBIv2
from src.models.light_abc_v3 import LightABCV3, B_MODES, SSBIv3
from scripts import train_light_abc_v3 as task


def main():
    os.chdir(ROOT); torch.set_num_threads(2)
    assert torch.cuda.is_available()
    fake = SimpleNamespace(proj_c=SimpleNamespace(out_channels=384), boqs=[None, None])
    counts = {}; states = {}
    for mode in B_MODES:
        kind = 'a' if mode == 'none' else 'ab'
        torch.manual_seed(42); model = LightABCV3(fake, kind, mode, 42)
        counts[mode] = model.parameter_counts(); states[mode] = model.state_dict()
        assert counts[mode]['total'] < 300000
        torch.manual_seed(42); complete = LightABCV3(fake, 'abc', mode, 42)
        counts[mode+'_abc'] = complete.parameter_counts()
        assert counts[mode+'_abc']['total'] < 300000
        torch.manual_seed(42); original = LightABCV2(fake, 'abc', 'c12_bounded').state_dict()
        assert all(torch.equal(v, original[k]) for k, v in complete.state_dict().items() if k.startswith(('a.', 'c.')))
    assert states['region_l2match'].keys() == states['region_guided'].keys()
    assert all(torch.equal(v, states['region_guided'][k]) for k, v in states['region_l2match'].items())
    for grid in (20, 23):
        last = torch.randn(2, 768, grid, grid, device='cuda')
        source = SSBIv2(spatial=True)
        reference = SSBIv2(spatial=False).cuda()
        for mode in B_MODES:
            b = SSBIv3(mode, template=source).cuda()
            for amplitude in (0., .001, 1., 100.):
                raw = torch.randn_like(last)*amplitude
                _, out = b(last, raw)
                cap = .018 if mode == 'none' else .036 if mode == 'uniform_amp_ctrl' else .024
                assert (out['delta'].norm(dim=1)/last.norm(dim=1)).max() <= cap+2e-7
                assert (out['delta'].flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).max() <= .022+2e-7
                if mode in B_MODES[2:]: assert (out['energy_match_ratio']-1).abs().max() < 1e-5
                else: assert out['gate'].flatten(1).std(1, unbiased=False).max() < 1e-7
                if amplitude == 0: assert out['delta'].count_nonzero() == 0
                if mode == 'none':
                    _, original = reference(last, raw)
                    assert torch.equal(out['delta'], original['delta']), 'Baseline forward rounding drift'
    base = dict(r1=1500, boundary256_margin=.01, worst10_margin=.001, safety_vs_a=dict(rate=0.))
    names = ('boq', 'a_ref', 'ab_amp_ctrl', 'ab_pixel_l2match', 'ab_region_l2match', 'ab_region_guided')
    b_summary = dict(grids={str(g): {n: deepcopy(base) for n in names} for g in (23, 20)},
                     last128={n: dict(parameters=dict(total=counts[m]['total'])) for n, m in [('ab_pixel_l2match', 'pixel_l2match'), ('ab_region_l2match', 'region_l2match'), ('ab_region_guided', 'region_guided')]})
    for grid in ('23', '20'):
        for n in names[3:]: b_summary['grids'][grid][n].update(boundary256_margin=.011, worst10_margin=.001-.0001, safety_vs_a=dict(rate=.01))
    old_sha, old_read = task.sha, task.read
    task.sha = lambda _: 'unit-test'
    try:
        result = task.select_b(b_summary)
        assert result['passed'] and result['selected_b_mode'] == 'region_l2match'
        for grid, key, value in [('23', 'boundary256_margin', .01), ('23', 'worst10_margin', .001-.0001001),
                                  ('20', 'r1', 1499), ('23', 'safety_vs_a', dict(rate=.010001)),
                                  ('20', 'safety_vs_a', dict(rate=.010001))]:
            trial = deepcopy(b_summary)
            for n in names[3:]: trial['grids'][grid][n][key] = value
            assert not task.select_b(trial)['passed'], (grid, key)
        # The amplitude control cannot win even with an artificially huge score.
        trial = deepcopy(b_summary)
        trial['grids']['23']['ab_amp_ctrl']['boundary256_margin'] = 100.
        assert task.select_b(trial)['selected_b_mode'] == 'region_l2match'
        selection = dict(selected_arm='ab_region_l2match', selected_b_mode='region_l2match')
        task.read = lambda path: selection if str(path).endswith('b_selection.json') else b_summary
        c_row = dict(r1=1500, boundary256_margin=.012, safety_vs_selected_ab=dict(rate=.015),
                     diagnostics=dict(abc_vs_own_ab_cosine_distance=dict(mean=.030)))
        c_summary = dict(grids={str(g): dict(abc_pilot=deepcopy(c_row)) for g in (23, 20)})
        assert task.select_c(c_summary)['passed']
        for key, value in [('boundary256_margin', .011), ('safety_vs_selected_ab', dict(rate=.015001)),
                           ('diagnostics', dict(abc_vs_own_ab_cosine_distance=dict(mean=.030001)))]:
            trial = deepcopy(c_summary); trial['grids']['23']['abc_pilot'][key] = value
            assert not task.select_c(trial)['passed'], key
        trial = deepcopy(c_summary); trial['grids']['20']['abc_pilot']['r1'] = 1499
        assert not task.select_c(trial)['passed']
    finally:
        task.sha, task.read = old_sha, old_read
    # Four-gallery ordering: 512 distinct heldout images appear in3 galleries each.
    ids = np.concatenate([(np.arange(4096, 4224)[:, None]*4+np.asarray([x for x in range(4) if x != v])[None]).reshape(-1) for v in range(4)])
    unique, occurrence = np.unique(ids, return_counts=True)
    assert len(ids) == 1536 and len(unique) == 512 and (occurrence == 3).all()
    assert 'src.dataloaders.valid.pittsburgh' not in sys.modules and 'src.dataloaders.valid.mapillary_sls' not in sys.modules
    task.write(task.OUT/'preflight_checks.json', dict(passed=True, parameters=counts,
        tests=['v2 A/C initialization equality', 'region/guided equality', 'none delta bitwise v2 at both grids',
               'zero and extreme radial bounds', 'energy match', 'both gate thresholds inclusive/strict',
               'amplitude arm cannot win', 'four galleries1536 episodes/512 images', 'no public imports']))
    print('V3 PREFLIGHT PASSED: '+str(counts), flush=True)


if __name__ == '__main__': main()
