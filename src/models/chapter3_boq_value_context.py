"""Use four context slots to modify only the second BoQ block's values."""

import weakref

import torch
from torch import nn
from torch.nn import functional as F


class BoQValueContext(nn.Module):
    def __init__(self, aggregator, spatial, width=64, rho=.025):
        super().__init__()
        self._boq = weakref.ref(aggregator)
        self.spatial = spatial
        self.width = width
        self.rho = rho
        self.norm = nn.LayerNorm(width)
        self.pool = nn.Linear(width, 4, bias=False)
        self.hidden = nn.Linear(width, width)
        self.up = nn.Linear(width, aggregator.norm_input.normalized_shape[0], bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, base, packed):
        boq = self._boq()
        block = boq.boqs[1]
        b = len(base)
        q = block.queries.shape[1]
        h = block.cross_attn.num_heads
        d = block.cross_attn.embed_dim
        n = (packed.shape[1] - 2*q*d - 1) // (self.width + h*q)
        local, weights, first, second, radius = packed.split(
            (n*self.width, h*q*n, q*d, q*d, 1), dim=1)
        local = self.norm(local.view(b, n, self.width))
        logits = self.pool(local).transpose(1, 2)
        if self.spatial:
            edge = int(n**.5)
            if edge**2 != n:
                raise ValueError('Spatial readout requires the original square patch lattice')
            row = torch.arange(edge, device=local.device) * 2 // edge
            quadrants = (2*row[:, None] + row[None, :]).flatten()
            support = torch.arange(4, device=local.device)[:, None] == quadrants
            logits = logits.masked_fill(~support, -torch.inf)
        context = logits.softmax(dim=-1) @ local
        routing = (local @ context.transpose(1,2) / self.width**.5).softmax(dim=-1)
        slot_delta = self.up(F.gelu(self.hidden(context)))
        cap = (self.rho * radius)[:, :, None]
        scale = cap / slot_delta.norm(dim=-1, keepdim=True).clamp_min(cap.clamp_min(1e-8))
        slot_delta = slot_delta * scale

        # Attention and W_V are frozen. Associativity applies the tokenwise
        # value correction without materializing all corrected value tokens.
        attention = weights.view(b, h, q, n)
        slot_attention = attention @ routing[:, None]
        wv = block.cross_attn.in_proj_weight[2*d:]
        values = F.linear(slot_delta, wv).view(b, 4, h, d//h).transpose(1, 2)
        correction = (slot_attention @ values).transpose(1, 2).reshape(b, q, d)
        correction = F.linear(correction, block.cross_attn.out_proj.weight)
        first = first.view(b, q, d)
        second = second.view(b, q, d)
        modified = self._descriptor(boq, first, second + correction)
        # The cached base was computed at encoder microbatch size. Compare
        # like-sized readouts here so an exact zero correction stays zero.
        with torch.no_grad():
            anchor = self._descriptor(boq, first, second)
        delta = modified - anchor
        return F.normalize(base + delta, dim=1), delta

    @staticmethod
    def _descriptor(boq, first, second):
        merged = torch.cat((first, boq.boqs[1].norm_out(second)), dim=1)
        return F.normalize(boq.fc(merged.transpose(1, 2)).flatten(1), dim=1)
