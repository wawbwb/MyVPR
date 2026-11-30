"""Matched pointwise and spatial-relation corrections before frozen BoQ."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatialRelationCorrection(nn.Module):
    def __init__(self, mode, channels=768, width=128, side=4, cap=.025):
        super().__init__()
        if mode not in ('channel', 'spatial', 'shuffled'):
            raise ValueError('Unknown spatial relation control')
        self.mode, self.side, self.cap = mode, side, cap
        self.norm = nn.LayerNorm(channels)
        self.down = nn.Conv2d(channels, width, 1)
        self.node_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width*2), nn.GELU(), nn.Linear(width*2, width))
        self.up = nn.Conv2d(width, channels, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        row, col = torch.meshgrid(torch.arange(side), torch.arange(side), indexing='ij')
        frequency = torch.exp(-math.log(10000)*torch.arange(width//4)/(width//4))
        x, y = col.flatten()[:,None]*frequency, row.flatten()[:,None]*frequency
        self.register_buffer('positions', torch.cat((x.sin(),x.cos(),y.sin(),y.cos()),dim=1))
        rng = torch.Generator().manual_seed(119)
        self.register_buffer('permutations', torch.stack([torch.randperm(side**2,generator=rng) for _ in range(64)]))

    def forward(self, features):
        b,c,h,w = features.shape
        normalized = self.norm(features.flatten(2).transpose(1,2)).transpose(1,2).reshape(b,c,h,w)
        compressed = self.down(normalized)
        nodes = F.adaptive_avg_pool2d(compressed,self.side).flatten(2).transpose(1,2)
        tokens = self.node_norm(nodes)
        if self.mode == 'channel':
            q,k,v = F.linear(tokens,self.attention.in_proj_weight,self.attention.in_proj_bias).chunk(3,dim=-1)
            mixed = self.attention.out_proj(v + F.gelu(q)*k.sigmoid())
        else:
            positions = self.positions[None].expand(b,-1,-1)
            if self.mode == 'shuffled':
                bits = features.detach()[:,:6].mean(dim=(2,3)) > 0
                identity = (bits.long() * (2**torch.arange(6,device=features.device))).sum(dim=1)
                positions = self.positions[self.permutations[identity]]
            mixed = self.attention(tokens+positions,tokens+positions,tokens,need_weights=False)[0]
        nodes = nodes+mixed
        nodes = nodes+self.ffn(self.ffn_norm(nodes))
        context = nodes.transpose(1,2).reshape(b,-1,self.side,self.side)
        raw = self.up(F.interpolate(context,(h,w),mode='bilinear',align_corners=False))
        radius = self.cap*features.flatten(1).norm(dim=1).clamp_min(1e-8)
        norm = raw.flatten(1).norm(dim=1)
        delta = raw * (radius/norm.clamp_min(radius))[:,None,None,None]
        return features+delta, delta
