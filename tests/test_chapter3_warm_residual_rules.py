from types import SimpleNamespace

import pytest
import torch

from scripts.chapter3_warm_residual_rules import configure
from src.models.conv_residual_ablation import residual_from_raw


@pytest.mark.parametrize('cell,rule',[('linear','linear_residual'),('fixed','fixed_tanh')])
def test_constant_controls_use_identical_scale_and_different_amplitude_rule(cell,rule):
    model=SimpleNamespace(neck=SimpleNamespace(arm='rms_tanh',output_scale=.25),residual_arm='rms_tanh')
    configure(model,cell,2.)
    assert model.neck.arm==model.residual_arm==rule and model.neck.output_scale==.5
    raw=torch.tensor([[[[3.]]]])
    actual=model.neck.output_scale*residual_from_raw(torch.ones_like(raw),raw,model.neck.arm)
    expected=.05*(raw if cell=='linear' else raw.tanh())
    torch.testing.assert_close(actual,expected)
