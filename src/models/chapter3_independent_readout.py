"""Independent BoQ readout for a bounded cross-depth complement."""
from types import MethodType

import torch
from torch.nn import functional as F

from src.models.conv_residual_ablation import residual_from_raw


def mix_descriptor(warm, vanilla, independent):
    return F.normalize(warm + (independent - vanilla), dim=-1)


def independent_aggregate(self, l8, l10, last, auxiliary=False):
    if auxiliary:
        raise ValueError('This probe does not use auxiliary heads')
    neck = self.neck
    b, _, h, w = last.shape
    tokens = last.flatten(2).transpose(1,2)
    with torch.no_grad():
        aligned = [p(n(tokens)).transpose(1,2).reshape(b,-1,h,w)
                   for p,n in zip(neck.projections, neck.norms)]
        anchor = neck.up(neck.stages[1](neck.stages[0](*aligned[:2]),aligned[2]))
        r_anchor = neck.output_scale * residual_from_raw(last,anchor,'rms_tanh')
        warm = self.readout(last+r_anchor)
        vanilla = self.readout(last)
    views = (last,last,last) if neck.arm=='b_last_condition' else (l8,l10,last)
    addition, stats = neck.complement(views)
    r_add = neck.output_scale * residual_from_raw(last,addition,'rms_tanh')
    independent = self.readout(last+r_add)
    result = mix_descriptor(warm,vanilla,independent)
    with torch.no_grad():
        stats['descriptor_drift'] = (result-warm).norm(dim=-1)
        stats['complement_effect_relative_l2'] = (r_add.flatten(1).norm(dim=-1)
                    /last.flatten(1).norm(dim=-1).clamp_min(1e-8))
    neck.last_conditional_stats=stats
    return result, r_add


def attach(model):
    model.aggregate=MethodType(independent_aggregate,model)
    return model
