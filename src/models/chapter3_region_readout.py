"""Equal-capacity global and spatially supported residual readout heads."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualReadout(nn.Module):
    def __init__(self, spatial, width=64, cap=.01):
        super().__init__()
        self.spatial = spatial
        self.cap = cap
        self.norm = nn.LayerNorm(width)
        self.slot_logits = nn.Linear(width, 4, bias=False)
        self.hidden = nn.Linear(4 * width, width)
        self.output = nn.Linear(width, 12288, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, base, residual):
        batch, channels, height, width = residual.shape
        tokens = self.norm(residual.flatten(2).transpose(1, 2))
        scores = self.slot_logits(tokens).transpose(1, 2)
        if self.spatial:
            row = torch.arange(height, device=residual.device) * 2 // height
            col = torch.arange(width, device=residual.device) * 2 // width
            quadrants = (row[:, None] * 2 + col).reshape(-1)
            supported = torch.arange(4, device=residual.device)[:, None] == quadrants
            scores = scores.masked_fill(~supported, -torch.inf)
        pools = scores.softmax(dim=-1) @ tokens
        raw = self.output(F.gelu(self.hidden(pools.reshape(batch, 4 * channels))))
        delta = raw * (self.cap / raw.norm(dim=1, keepdim=True).clamp_min(self.cap))
        return F.normalize(base + delta, dim=1), delta
