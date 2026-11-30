"""Chapter 3: matched shared-limit and branch-limit feature injection."""
import torch
from torch.nn import functional as F

from src.models.conditional_complement import AnchoredConditionalNeck
from src.models.conv_residual_ablation import residual_from_raw


ARMS = {
    'last_shared': (False, False),
    'cross_shared': (True, False),
    'last_split': (False, True),
    'cross_split': (True, True),
}
# A fixed share of the available directional headroom, not a sweep parameter.
HEADROOM_SHARE = .25


def inject(last, anchor, complement, split, output_scale=.25):
    if not split:
        return output_scale * residual_from_raw(last, anchor + complement, 'rms_tanh')
    # a + s - a*|s| moves a toward the relevant bound, +/-1, by |s|.
    # This leaves the warm anchor unchanged at s=0, retains its exact cap,
    # and gives the zero-initialized complement a nonzero derivative.
    a = anchor.tanh()
    s = HEADROOM_SHARE * complement.tanh()
    response = a + (s - a * s.abs())
    rms = last.square().mean(1, keepdim=True).sqrt().detach()
    return output_scale * (.1 * rms * response)


class InjectionFactorialNeck(AnchoredConditionalNeck):
    def __init__(self, original, arm, channels=768, dim=128, rank=32):
        cross, self.split_injection = ARMS[arm]
        super().__init__(original, 'c_cross_condition' if cross else 'b_last_condition',
                         channels=channels, dim=dim, rank=rank)

    def forward(self, layers, auxiliary=False):
        if len(layers) != 3 or any(x.ndim != 4 or x.shape != layers[-1].shape
                                  for x in layers):
            raise ValueError('Three matched BCHW feature maps required')
        last = layers[-1]
        b, _, h, w = last.shape
        tokens = last.flatten(2).transpose(1, 2)
        aligned = [project(norm(tokens)).transpose(1, 2).reshape(b, -1, h, w)
                   for norm, project in zip(self.norms, self.projections)]
        first = self.stages[0](aligned[0], aligned[1])
        final = self.stages[1](first, aligned[2])
        anchor = self.up(final)
        inputs = (last, last, last) if self.arm == 'b_last_condition' else layers
        addition, stats = self.complement(inputs)
        residual = inject(last, anchor, addition, self.split_injection, self.output_scale)
        with torch.no_grad():
            anchor_only = self.output_scale * residual_from_raw(last, anchor, 'rms_tanh')
            effect = (residual.detach() - anchor_only).flatten(1).norm(dim=1)
            stats.update(
                anchor_raw_rms=anchor.square().mean((1, 2, 3)).sqrt(),
                addition_rms=addition.square().mean((1, 2, 3)).sqrt(),
                anchor_abs_ge_3=(anchor.abs() >= 3).float().mean((1, 2, 3)),
                complement_effect_relative_l2=effect / last.flatten(1).norm(dim=1).clamp_min(1e-8),
            )
        self.last_raw = (anchor.detach() + addition.detach())
        self.last_conditional_stats = stats
        aux = tuple(F.normalize(head(x.mean((2, 3))), dim=-1)
                    for head, x in zip(self.aux, (first, final))) if auxiliary else ()
        return last + residual, aux, residual
