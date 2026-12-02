"""Residual geometric scoring with the original appearance matcher."""
import math

import torch
from torch import nn

from .rerank_head import RerankHead
from .rerank_head import LocalFlow, coords, distances


class ResidualFlow(LocalFlow):
    def __init__(self, angular=False):
        super().__init__()
        self.angular = angular
        if angular:
            del self.log_sigma_disp
            self.log_sigma_ang = nn.Parameter(torch.tensor(math.log(0.50)))
        self.kind = 'res_scale_flow' if angular else 'res_flow'

    def forward(self, matches, mass, grid):
        xy = coords(grid, matches.device)
        position = torch.exp(-distances(xy) / (2 * self.log_sigma_pos.exp().clamp(.08,.60).square()))
        off_diagonal = ~torch.eye(len(xy), device=matches.device, dtype=torch.bool)
        weights = mass.unsqueeze(-1) * mass.unsqueeze(-2) * (position * off_diagonal)
        if self.angular:
            target = xy[matches.argmax(dim=-1)]
            u = xy.unsqueeze(1) - xy.unsqueeze(0)
            v = target.unsqueeze(2) - target.unsqueeze(1)
            cosine = (v * u).sum(-1) / (v.norm(dim=-1) * u.norm(dim=-1) + 1e-6)
            cosine = cosine.masked_fill(~off_diagonal, 0.)
            consistency = torch.exp(-(1 - cosine) / (2 * self.log_sigma_ang.exp().square()))
        else:
            delta = (matches @ xy) / (matches.sum(-1, keepdim=True) + 1e-6) - xy
            consistency = torch.exp(-distances(delta) / (2 * self.log_sigma_disp.exp().clamp(.05,.50).square()))
        flow = (weights * consistency).sum(dim=(-1,-2)) / (weights.sum(dim=(-1,-2)) + 1e-8)
        return mass.sum(dim=-1) * (1 + flow)

    def constrain(self):
        if self.angular:
            self.log_sigma_pos.clamp_(math.log(.08), math.log(.60))
        else:
            super().constrain()

    def report(self):
        if not self.angular:
            return super().report()
        return dict(geometry=self.kind, sigma_pos=float(self.log_sigma_pos.detach().exp()),
                    sigma_ang=float(self.log_sigma_ang.detach().exp()))


def make_refine_head(arm, pca):
    head = RerankHead('r3', pca, 'geo_local_flow')
    head.geometry = ResidualFlow(angular=arm == 'R3_res_scale_flow')
    return head
