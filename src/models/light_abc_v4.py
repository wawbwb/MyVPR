"""Exact final-amplitude spatial allocation and orthogonal image budget head."""
import torch
from torch import nn
from torch.nn import functional as F
from src.models.light_abc_v2 import LightABCV2
from src.models.light_abc_v3 import SSBIv3, energy_ratio

B_MODES = ('none', 'pixel_exact', 'region_exact', 'budget_only', 'region_budget')
SPATIAL_MODES = ('pixel_exact', 'region_exact', 'region_budget')


def image_bound(local, last):
    ratio = local.flatten(1).norm(dim=1)/(.022*last.flatten(1).norm(dim=1)).clamp_min(1e-12)
    scale = (1+ratio.pow(4)).pow(-.25)
    return local*scale[:, None, None, None], scale


class SSBIv4(nn.Module):
    def __init__(self, mode, template, seed=42):
        super().__init__()
        if mode not in B_MODES: raise ValueError(mode)
        self.mode = mode; self.spatial = mode in SPATIAL_MODES
        self.adaptive_budget = mode in ('budget_only', 'region_budget')
        if self.spatial:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+31003)
                old_mode = 'pixel_l2match' if mode == 'pixel_exact' else 'region_l2match'
                self.spatial_score = SSBIv3(old_mode, template=template)
        if self.adaptive_budget:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+41003)
                self.img_head = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
                nn.init.normal_(self.img_head[-1].weight, std=.01)
                nn.init.zeros_(self.img_head[-1].bias)

    def budget_scale(self, last):
        if not self.adaptive_budget:
            return last.new_ones((len(last), 1, 1, 1))
        with torch.no_grad():
            length = last.norm(dim=1)
            mean = length.mean((1, 2))
            mean_l = mean/25.
            relative_std = length.std((1, 2), unbiased=False)/mean.clamp_min(1e-12)
            homog = F.cosine_similarity(last, last.mean((2, 3), keepdim=True), dim=1).mean((1, 2))
            grid = last.new_full((len(last),), (last.shape[-2]*last.shape[-1]-460.)/100.)
            statistics = torch.stack((mean_l, relative_std, homog, grid), dim=1).detach()
        return (1+.22*self.img_head(statistics).tanh())[:, :, None, None]

    def forward(self, last, raw):
        norm = last.norm(dim=1, keepdim=True)
        proposal = .25*norm*(last.shape[1]**-.5)*raw
        ratio = proposal.norm(dim=1, keepdim=True)/(.036*norm).clamp_min(1e-12)
        bounded = proposal*(1+ratio.pow(4)).pow(-.25)
        base = bounded*.5  # Exactly the v2/v3 A-reference operation order.
        s_img = self.budget_scale(last)
        target = s_img*base if self.adaptive_budget else base
        coarse = None
        if self.spatial:
            score, coarse, _ = self.spatial_score.scores(last)
            modulation = 1+.14*(score-score.mean((2, 3), keepdim=True)).tanh()
            candidate = target*modulation
            e_ref = target.flatten(1).square().sum(1)+1e-12
            e_candidate = candidate.flatten(1).square().sum(1)+1e-12
            matched = candidate*(e_ref/e_candidate).sqrt()[:, None, None, None]
        else:
            modulation = last.new_ones((len(last), 1, *last.shape[-2:])); matched = target
        # No additional per-patch radial bound: a=.14 analytically guarantees it.
        delta, scale = image_bound(matched, last)
        with torch.no_grad():
            counterfactual, _ = image_bound(target.detach(), last.detach())
            counterfactual_ratio = energy_ratio(delta.detach(), counterfactual)
        return (last+delta).contiguous(), dict(raw=raw, gate=modulation, delta=delta,
            v_base=base, target_base=target, matched=matched, post_local=matched, image_scale=scale,
            s_img=s_img, scores_6x6=coarse,
            energy_match_ratio=energy_ratio(matched, target),
            final_counterfactual_ratio=counterfactual_ratio,
            final_energy_ratio=energy_ratio(delta, base),
            post_local_energy_ratio=energy_ratio(matched, base))


class LightABCV4(LightABCV2):
    def __init__(self, aggregator, kind='abc', b_mode='region_exact', seed=42):
        super().__init__(aggregator, kind, 'c12_bounded')
        if kind == 'a' and b_mode != 'none': raise ValueError('A reference must use none')
        self.b_mode = b_mode
        self.b = SSBIv4(b_mode, template=self.b, seed=seed)
