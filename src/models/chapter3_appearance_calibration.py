"""Per-image channel statistics condition a bounded affine feature correction."""

import torch
from torch import nn
from torch.nn import functional as F


class AppearanceCalibration(nn.Module):
    def __init__(self, shuffled=False, channels=768, hidden=128, cap=.00625):
        super().__init__()
        self.shuffled,self.cap=shuffled,cap
        self.condition=nn.Sequential(nn.LayerNorm(2*channels),nn.Linear(2*channels,hidden),
                                     nn.GELU(),nn.Linear(hidden,2*channels))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
        rng=torch.Generator().manual_seed(119)
        self.register_buffer('channel_order',torch.stack([torch.randperm(channels,generator=rng) for _ in range(64)]))

    def forward(self,features):
        mean=features.mean((2,3),keepdim=True)
        std=(features.var((2,3),unbiased=False,keepdim=True)+1e-6).sqrt()
        statistics=torch.cat((mean.flatten(1),std.flatten(1).log()),dim=1)
        if self.shuffled:
            first,second=statistics.chunk(2,dim=1)
            sample=mean.flatten(1)[:,::32]
            weights=torch.arange(1,sample.shape[1]+1,device=features.device)
            identity=((sample*1000).round().long()*weights).sum(dim=1).remainder(64)
            order=self.channel_order[identity]
            statistics=torch.cat((first.gather(1,order),second.gather(1,order)),dim=1)
        gamma,beta=self.condition(statistics).chunk(2,dim=1)
        raw=gamma[:,:,None,None]*(features-mean)/std+beta[:,:,None,None]
        radius=self.cap*features.flatten(1).norm(dim=1).clamp_min(1e-8)
        delta=raw*(radius/raw.flatten(1).norm(dim=1).clamp_min(radius))[:,None,None,None]
        return features+delta,delta
