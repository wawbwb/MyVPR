"""Original per-patch LocalFlow consensus with an angular kernel."""
import math

import torch
from torch import nn

from .rerank_head import RerankHead
from .rerank_head import LocalFlow, coords, distances


class ScaleFlow(LocalFlow):
    kind = 'scale_flow'

    def __init__(self):
        super().__init__()
        del self.log_sigma_disp
        self.log_sigma_ang = nn.Parameter(torch.tensor(math.log(0.50)))

    def forward(self, matches, mass, grid):
        xy = coords(grid, matches.device)
        target = xy[matches.argmax(dim=-1)]
        off_diag = ~torch.eye(len(xy), dtype=torch.bool, device=xy.device)
        u = xy[None, :, :] - xy[:, None, :]
        v = target[:, None, :, :] - target[:, :, None, :]
        query_norm = u.norm(dim=-1).masked_fill(~off_diag, 1.)
        cosine = (u * v).sum(-1) / (query_norm * (v.norm(dim=-1) + 1e-6))
        angular = torch.exp(-(1 - cosine) / self.log_sigma_ang.exp().square())
        position = torch.exp(-distances(xy) / (2 * self.log_sigma_pos.exp().clamp(.08, .60).square()))
        position = position * off_diag
        column = mass.unsqueeze(-1)
        consensus = ((position * angular) @ column).squeeze(-1)
        consensus = consensus / ((position @ column).squeeze(-1) + 1e-6)
        return (mass * consensus).mean(-1)

    def constrain(self):
        self.log_sigma_pos.clamp_(math.log(.08), math.log(.60))

    def report(self):
        return dict(geometry=self.kind, sigma_pos=float(self.log_sigma_pos.detach().exp()),
                    sigma_ang=float(self.log_sigma_ang.detach().exp()))


def make_scale_head(pca):
    head = RerankHead('r3', pca, 'geo_local_flow')
    head.geometry = ScaleFlow()
    return head
