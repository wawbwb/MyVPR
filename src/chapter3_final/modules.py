from math import sqrt
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

DELTA = 1 / sqrt(128)

class SCDN(nn.Module):
    def __init__(self, channels=512, reduction=16):
        super().__init__()
        self.style_norm = nn.InstanceNorm2d(channels//2, affine=True, eps=1e-5)
        self.content_norm = nn.LayerNorm(channels//2, eps=1e-5)
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                nn.Linear(channels, channels//reduction), nn.ReLU(),
                                nn.Linear(channels//reduction, channels), nn.Sigmoid())
        self.collect = False

    def forward(self, value):
        with torch.autocast('cuda', enabled=False):
            style, content = value.float().chunk(2, dim=1)
            style = self.style_norm(style)
            content = self.content_norm(content.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        normalized = torch.cat((style, content), dim=1).to(value.dtype)
        gate = self.se(normalized)
        output = normalized * gate[:, :, None, None]
        if self.collect:
            assert all(torch.isfinite(x).all() for x in (style, content, normalized, gate, output))
            self.telemetry = torch.stack([half.float().mean(1) for half in gate.chunk(2, dim=1)], dim=1)
        return output

def pooled(agg, inputs, sinkhorn):
    features, token = inputs
    local = agg.cluster_features(features).flatten(2)
    scores = agg.score(features).flatten(2)
    global_token = agg.token_features(token)
    prob = sinkhorn(scores, agg.dust_bin, 3).exp()[:, :-1]
    return global_token, (local.unsqueeze(2) * prob.unsqueeze(1)).sum(-1)

def off_diagonal_cosines(unit):
    k = unit.shape[1]
    gram = unit @ unit.transpose(1, 2)
    off_diagonal = ~torch.eye(k, device=gram.device, dtype=torch.bool)
    return gram[:, off_diagonal]

def whiten(units):
    with torch.autocast('cuda', enabled=False):
        units = units.float()
        eye = torch.eye(units.shape[1], device=units.device, dtype=units.dtype)
        gram = units @ units.transpose(1, 2) + 1e-5 * eye
        y = gram / (gram.norm(p='fro', dim=(1, 2), keepdim=True) + 1e-6)
        z = eye.expand_as(y)
        for _ in range(3):
            t = 0.5 * (3 * eye - z @ y)
            y, z = y @ t, t @ z
        return F.normalize(z @ units, dim=-1)

def assemble(token, unit):
    return F.normalize(torch.cat((F.normalize(token, dim=-1), unit.flatten(1)), dim=-1), dim=-1)

def dicw_forward(agg, features, sinkhorn):
    token, raw = pooled(agg, features, sinkhorn)
    unit = F.normalize(raw, dim=1)
    before = unit.transpose(1, 2)
    after = whiten(before)
    if agg.collect_whitening:
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            agg.whitening_check = {
                'pre_white_cosine_squared': float(off_diagonal_cosines(before.float()).square().mean()),
                'post_white_cosine_squared': float(off_diagonal_cosines(after).square().mean()),
            }
    return assemble(token, after.transpose(1, 2).to(unit.dtype))

def cluster_decoupling(units):
    cos = off_diagonal_cosines(units.float())
    return 0.5 * ((cos.abs() - DELTA).clamp_min(0) / (1 - DELTA)).square().mean()

def install_scdn(model):
    agg = model.aggregator
    for name in ('cluster_features', 'score'):
        conv, *rest = getattr(agg, name)
        setattr(agg, name, nn.Sequential(conv, SCDN(), *rest))
    return model


def install_dicw(model, sinkhorn):
    agg = model.aggregator
    agg.collect_whitening = False

    def forward(self, features):
        return dicw_forward(self, features, sinkhorn)

    agg.forward = MethodType(forward, agg)
    return model


def scdn_layers(model):
    return model.aggregator.cluster_features[1], model.aggregator.score[1]
