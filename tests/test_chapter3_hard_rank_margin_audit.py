import pytest
import torch

from scripts.chapter3_hard_rank_margin_audit import compare, extrema


def test_switches_and_corrected_margin_decompose():
    g = [[0, 1], [0, 1]]
    a = extrema(torch.tensor([[.1,.3,.4,.2], [.6,.2,.5,.1]]), g)
    b = extrema(torch.tensor([[.6,.3,.5,.4], [.2,.3,.4,.7]]), g, a)
    out = compare(a,b,[False,True],[True,False])
    x,y = out['cases']
    assert x['delta_positive'] == pytest.approx(.3)
    assert x['delta_negative'] == pytest.approx(.1)
    assert x['delta_fixed_positive'] == pytest.approx(0.)
    assert y['before_negative_id'] != y['after_negative_id']
    assert out['groups']['corrected']['delta_margin']['mean'] == pytest.approx(.2)
    assert out['groups']['regressed']['delta_margin']['mean'] == pytest.approx(-.5)
