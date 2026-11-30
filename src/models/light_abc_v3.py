"""B mechanism controls; MLGA and bounded ICQC are read-only v2 definitions."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from src.models.light_abc_vpr import map_norm
from src.models.light_abc_v2 import LightABCV2

B_MODES = ('none', 'uniform_amp_ctrl', 'pixel_l2match', 'region_l2match', 'region_guided')


def radial(value, last, cap):
    ratio = value.norm(dim=1, keepdim=True)/(cap*last.norm(dim=1, keepdim=True)).clamp_min(1e-12)
    return value*(1+ratio.pow(4)).pow(-.25)


def energy_ratio(value, reference):
    ref = reference.flatten(1).norm(dim=1)
    return torch.where(ref > 0, value.flatten(1).norm(dim=1)/ref.clamp_min(1e-30), torch.ones_like(ref))


class SSBIv3(nn.Module):
    def __init__(self, mode, template=None):
        super().__init__()
        if mode not in B_MODES: raise ValueError(mode)
        self.mode = mode; self.spatial = mode in B_MODES[2:]
        if mode == 'pixel_l2match':
            assert template is not None
            self.pixel = deepcopy(template)
        elif mode in ('region_l2match', 'region_guided'):
            self.region_head = nn.Sequential(nn.Conv2d(768, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
            nn.init.normal_(self.region_head[-1].weight, std=.01)
            nn.init.zeros_(self.region_head[-1].bias)

    def scores(self, last):
        if self.mode == 'pixel_l2match':
            b = self.pixel; u = b.proj(map_norm(last, b.norm))
            with torch.no_grad():
                homog = F.cosine_similarity(last, last.mean((2, 3), keepdim=True), dim=1)[:, None]
                length = last.norm(dim=1, keepdim=True)
                relative = length/length.mean((2, 3), keepdim=True).clamp_min(1e-12)
                centered = (u.detach()-u.detach().mean((2, 3), keepdim=True)).norm(dim=1, keepdim=True)
            clue = torch.cat((u, homog, relative, centered), dim=1)
            return b.gate_out(F.gelu(b.local(F.gelu(b.mix(clue))))), None, None
        tiles = F.adaptive_avg_pool2d(last, (6, 6))
        tiles = F.normalize(tiles-tiles.mean((2, 3), keepdim=True), dim=1)
        coarse = self.region_head(tiles)
        return F.interpolate(coarse, last.shape[-2:], mode='bilinear', align_corners=False), coarse, tiles.detach()

    def forward(self, last, raw):
        norm = last.norm(dim=1, keepdim=True)
        proposal = .25*norm*(last.shape[1]**-.5)*raw
        ratio = proposal.norm(dim=1, keepdim=True)/(.036*norm).clamp_min(1e-12)
        # Preserve v2 a_v2's exact floating-point operation order.
        bounded = proposal*(1+ratio.pow(4)).pow(-.25)
        base = bounded*.5
        coarse = tiles = None
        if self.mode == 'none':
            modulation = base.new_ones((len(last), 1, *last.shape[-2:])); matched = local = base
        elif self.mode == 'uniform_amp_ctrl':
            modulation = base.new_full((len(last), 1, *last.shape[-2:]), 1.328)
            matched = base*1.328; local = radial(matched, last, .036)
        else:
            score, coarse, tiles = self.scores(last)
            centered = score-score.mean((2, 3), keepdim=True)
            modulation = 1+.30*centered.tanh()
            candidate = base*modulation
            ref_energy = base.flatten(1).square().sum(1)+1e-12
            cand_energy = candidate.flatten(1).square().sum(1)+1e-12
            matched = candidate*(ref_energy/cand_energy).sqrt()[:, None, None, None]
            local = radial(matched, last, .024)
        image_ratio = local.flatten(1).norm(dim=1)/(.022*last.flatten(1).norm(dim=1)).clamp_min(1e-12)
        image_scale = (1+image_ratio.pow(4)).pow(-.25)
        delta = local*image_scale[:, None, None, None]
        return (last+delta).contiguous(), dict(raw=raw, gate=modulation, delta=delta,
            v_base=base, matched=matched, post_local=local, image_scale=image_scale,
            energy_match_ratio=energy_ratio(matched, base), post_local_energy_ratio=energy_ratio(local, base),
            final_energy_ratio=energy_ratio(delta, base), scores_6x6=coarse, tiles_norm=tiles)


class LightABCV3(LightABCV2):
    def __init__(self, aggregator, kind='abc', b_mode='region_l2match', seed=42):
        # Initializing v2 first keeps A and C exactly equal to the v2 seed,
        # independently of the architecture/parameter count of the new B.
        super().__init__(aggregator, kind, 'c12_bounded')
        template = self.b
        self.b_mode = b_mode
        if kind == 'a' and b_mode != 'none': raise ValueError('A uses the unchanged none baseline')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+31003)
            self.b = SSBIv3(b_mode, template=template)


def regional_kl(output, reference, positive, negative):
    assert output['scores_6x6'] is not None
    with torch.no_grad():
        assert positive.any(1).all() and negative.any(1).all()
        similarities = reference.detach()@reference.detach().T
        p_idx = similarities.masked_fill(~positive, -torch.inf).argmax(1)
        n_idx = similarities.masked_fill(~negative, -torch.inf).argmax(1)
        tiles = output['tiles_norm'].flatten(2).transpose(1, 2).detach()
        pos_sim = (tiles@tiles[p_idx].transpose(1, 2)).amax(-1)
        neg_sim = (tiles@tiles[n_idx].transpose(1, 2)).amax(-1)
        diff = pos_sim-neg_sim
        diff = (diff-diff.mean(1, keepdim=True))/diff.std(1, keepdim=True, unbiased=False).clamp_min(.02)
        target = F.softmax(diff.clamp(-2.5, 2.5), dim=1)
    loss = F.kl_div(F.log_softmax(output['scores_6x6'].flatten(1)/.5, dim=1), target, reduction='batchmean')
    return loss
