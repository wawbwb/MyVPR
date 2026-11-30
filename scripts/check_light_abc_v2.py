"""Engineering invariants and exact gate-edge checks; no public datasets."""
import os
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.light_abc_v2 import LightABCV2, ICQCv2, SSBIv2, MODES
from scripts import train_light_abc_v2 as task


def main():
    os.chdir(ROOT)
    assert torch.cuda.is_available()
    fake = SimpleNamespace(proj_c=SimpleNamespace(out_channels=384), boqs=[None, None])
    counts = {}
    models = {}
    for mode in MODES:
        torch.manual_seed(42)
        model = LightABCV2(fake, 'abc', mode)
        counts[mode] = model.parameter_counts()
        assert counts[mode]['total'] < 300000
        models[mode] = model.state_dict()
    for mode in MODES:
        for key, value in models[mode].items(): assert torch.equal(value, models['c12_bounded'][key]), (mode, key)
    for grid in (20, 23):
        last = torch.randn(2, 768, grid, grid, device='cuda')
        for spatial in (False, True):
            b = SSBIv2(spatial=spatial).cuda()
            for amplitude in (0., 1., 100.):
                raw = torch.randn_like(last)*amplitude
                _, out = b(last, raw)
                patch = out['delta'].norm(dim=1)/last.norm(dim=1)
                image = out['delta'].flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)
                assert patch.max() <= (.036 if spatial else .018)+2e-7
                assert image.max() <= .022+2e-7
                if amplitude == 0: assert out['delta'].count_nonzero() == 0
        for mode in MODES:
            c = ICQCv2(384, mode=mode).cuda()
            if c.use_c1:
                for layer in c.q_adapt_up: torch.nn.init.normal_(layer.weight, std=1.)
            if c.use_c2: torch.nn.init.constant_(c.scale, .7)
            x = torch.randn(2, grid*grid, 384, device='cuda')
            q0 = torch.randn(2, 64, 384, device='cuda'); scene = c.scene(x)
            q, bias, relative = c.calibrate(x, q0, scene, 0, (grid, grid))
            assert relative.max() <= .025+3e-7
            if not c.use_c1: assert torch.equal(q, q0)
            if c.use_c2:
                assert bias.shape == (2, 64, grid*grid) and bias.abs().max() <= .25
            else: assert bias is None
    # Unit-test each inequality, exact inclusivity, no-candidate stopping and tie.
    base = dict(r1=375, boundary64_margin=-.01, safety_degradation_rate=0., abc_vs_own_ab_cosine_distance=dict(mean=0.))
    summary = dict(grids={str(g): {name: deepcopy(base) for name in ('boq', 'ab_v2', 'abc_c1', 'abc_c2', 'abc_c12')} for g in (23, 20)},
                   last128={name: dict(parameters=dict(total=counts[mode]['total'])) for name, mode in [('abc_c1', 'c1_bounded'), ('abc_c2', 'c2_scene_bias'), ('abc_c12', 'c12_bounded')]})
    for g in ('23', '20'):
        summary['grids'][g]['ab_v2'].update(r1=376, boundary64_margin=-.005)
        for name in ('abc_c1', 'abc_c2', 'abc_c12'):
            summary['grids'][g][name].update(r1=376, boundary64_margin=-.002,
                safety_degradation_rate=.05, abc_vs_own_ab_cosine_distance=dict(mean=.030))
    original_sha = task.sha; task.sha = lambda _: 'unit-test'
    try:
        assert task.select(summary)['passed']
        # c1 is actually slightly smaller than c2; report counts honestly.
        assert task.select(summary)['selected_c_mode'] == 'c1_bounded'
        for key, value in [('r1', 374), ('boundary64_margin', -.005), ('safety_degradation_rate', .050001),
                           ('abc_vs_own_ab_cosine_distance', dict(mean=.030001))]:
            trial = deepcopy(summary)
            for name in ('abc_c1', 'abc_c2', 'abc_c12'): trial['grids']['23'][name][key] = value
            assert not task.select(trial)['passed'], key
        trial = deepcopy(summary)
        for name in ('abc_c1', 'abc_c2', 'abc_c12'): trial['grids']['20'][name]['r1'] = 374
        assert task.select(trial)['selected_c_mode'] is None
    finally:
        task.sha = original_sha
    assert 'src.dataloaders.valid.pittsburgh' not in sys.modules
    assert 'src.dataloaders.valid.mapillary_sls' not in sys.modules
    task.write(task.OUT/'preflight_checks.json', dict(passed=True, parameters=counts,
        checks=['native20/23 adverse radial bounds', 'inactive paths absent', 'common initialization identical',
                'C2 query exactly unchanged', 'all64 query biases', 'gate boundary inequalities and stop policy', 'no public imports']))
    print('PRECHECK PASSED '+str(counts), flush=True)


if __name__ == '__main__': main()
