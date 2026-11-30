"""Jointly trainable A, B, and C on frozen visual features."""

import torch
from torch import nn
from torch.nn import functional as F

from src.models.conditional_complement import ConditionalComplement


class RawResidual(nn.Module):
    """Reuse the two-stage convolutional anchor and conditional supplement."""

    def __init__(self, source):
        super().__init__()
        for name in ('norms', 'projections', 'stages', 'up'):
            self.add_module(name, getattr(source, name))
        self.complement = ConditionalComplement()
        # Small nonzero outputs allow B and all of A to receive gradients at step one.
        for head in (self.up, *(branch.up for branch in self.complement.branches)):
            nn.init.normal_(head.weight, std=.002)

    def forward(self, layers):
        last = layers[-1]
        batch, _, height, width = last.shape
        tokens = last.flatten(2).transpose(1, 2)
        aligned = [project(norm(tokens)).transpose(1, 2).reshape(batch, -1, height, width)
                   for norm, project in zip(self.norms, self.projections)]
        stage = self.stages[0](aligned[0], aligned[1])
        anchor = self.up(self.stages[1](stage, aligned[2]))
        supplement, _ = self.complement(layers)
        return anchor + supplement


class ResidualControl(nn.Module):
    """Apply RMS scaling and bound patch and image norms inside B."""

    def __init__(self, budget, patch_cap, adaptive):
        super().__init__()
        self.budget, self.patch_cap = budget, patch_cap
        self.scorer = (nn.Sequential(nn.Linear(768, 32), nn.GELU(), nn.Linear(32, 1))
                       if adaptive else None)

    def weights(self, last):
        if self.scorer is None:
            return 1.
        grid = 4
        h, w = last.shape[-2:]
        crop_h, crop_w = h // grid * grid, w // grid * grid
        top, left = (h - crop_h) // 2, (w - crop_w) // 2
        tiles = F.adaptive_avg_pool2d(last[..., top:top+crop_h, left:left+crop_w], grid)
        centered = tiles - tiles.mean(dim=(2, 3), keepdim=True)
        scores = self.scorer(F.normalize(centered.flatten(2).transpose(1, 2), dim=-1)).squeeze(-1)
        probabilities = F.softmax(scores / .2, dim=1)
        regional = (.8 + .2 * grid**2 * probabilities).sqrt().reshape(-1, 1, grid, grid)
        weighted = F.interpolate(regional, size=(crop_h, crop_w), mode='nearest')
        return F.pad(weighted, (left, w-left-crop_w, top, h-top-crop_h), value=1.)

    def forward(self, last, raw):
        feature_patch = last.norm(dim=1, keepdim=True)
        rms = feature_patch * (last.shape[1] ** -.5)
        proposal = .025 * rms * raw * self.weights(last)
        patch_scale = (self.patch_cap * feature_patch / proposal.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)
        local = proposal * patch_scale
        target = self.budget * last.flatten(1).norm(dim=1)
        image_scale = (target / local.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp(max=1.)
        return local * image_scale[:, None, None, None]


class JointAdapter(nn.Module):
    def __init__(self, raw, control, router, cross_layer):
        super().__init__()
        self.a, self.b, self.c = raw, control, router
        self.cross_layer = cross_layer

    def features(self, layers):
        last = layers[-1]
        z = self.a(layers if self.cross_layer else (last, last, last))
        delta = self.b(last, z)
        return (last + delta).contiguous(), delta
