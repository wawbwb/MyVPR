"""Capacity-matched, strictly pointwise replacement for Warm's spatial operators."""
import torch
from torch import nn
from torch.nn import functional as F


class PointwiseNine(nn.Module):
    def __init__(self, old):
        super().__init__()
        c=old.in_channels
        if (c<9 or old.out_channels!=c or old.groups!=c or old.kernel_size!=(3,3)
                or old.stride!=(1,1) or old.padding!=(1,1) or old.dilation!=(1,1)):
            raise ValueError('Expected a shape-preserving depthwise 3x3 convolution')
        # Preserve parameter names, shapes, values, biases and optimizer capacity.
        # Each coefficient sees a distinct channel at the same pixel.
        self.weight=old.weight
        self.bias=old.bias
        self.register_buffer('indices', (torch.arange(c,device=old.weight.device)[:,None]
                             +torch.arange(-4,5,device=old.weight.device))%c, persistent=False)

    def forward(self, x):
        c=len(self.weight)
        matrix=self.weight.new_zeros((c,c)).scatter(1,self.indices,self.weight.reshape(c,9))
        return F.conv2d(x,matrix[:,:,None,None],self.bias)


def strip_spatial(neck):
    for stage in neck.stages:
        if not isinstance(stage.spatial,nn.Identity):
            raise ValueError('Unexpected additional spatial operator')
        stage.shallow[0]=PointwiseNine(stage.shallow[0])
        stage.symmetric[0]=PointwiseNine(stage.symmetric[0])
        stage.conv_mixer.depthwise=PointwiseNine(stage.conv_mixer.depthwise)
    if any(m.kernel_size!=(1,1) for m in neck.modules() if isinstance(m,nn.Conv2d)):
        raise ValueError('A spatial convolution remains in the neck')
    if sum(isinstance(m,PointwiseNine) for m in neck.modules())!=6:
        raise ValueError('Expected exactly six replacements')
