"""Offline ResNet50/MixVPR and independently switchable MS-CCF/EMA/OG."""
import copy
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from src.models.backbones.resnet import ResNet
from src.models.aggregators.mixvpr import MixVPR

def relative(d,x):
    return d.float().flatten(1).norm(dim=1)/x.float().flatten(1).norm(dim=1).clamp_min(1e-12)

class Conditional(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Conv2d(128,128,3,padding=1,groups=128)
        self.project=nn.Conv2d(384,128,1)
        self.spatial=nn.Conv2d(384,1,1)
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(384,128,1),nn.GELU(),nn.Conv2d(128,128,1))
    def forward(self,l,top):
        l=F.gelu(self.local(l));joint=torch.cat([l,top,l-top],1)
        return self.project(joint)*self.spatial(joint).sigmoid()*self.channel(joint).sigmoid()

class MSCCF(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList([nn.Sequential(nn.Conv2d(c,128,1),nn.GroupNorm(8,128),nn.GELU()) for c in (256,512,1024)])
        self.anchor=nn.Sequential(nn.Conv2d(128,128,3,padding=1,groups=128),nn.GELU(),nn.Conv2d(128,128,1))
        self.conditional=nn.ModuleList([Conditional(),Conditional()])
        self.up=nn.Conv2d(128,1024,1,bias=False);nn.init.zeros_(self.up.weight)
        self.record=False
    def forward(self,c1,c2,c3):
        f1,f2,f3=[p(x) for p,x in zip(self.proj,(F.avg_pool2d(c1,4),F.avg_pool2d(c2,2),c3))]
        raw=self.up(self.anchor(f3)+self.conditional[0](f1,f3)+self.conditional[1](f2,f3))
        d=.25*c3.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(d.detach(),c3)
        return c3+d

class EMARes(nn.Module):
    def __init__(self):
        super().__init__()
        self.axis=nn.Conv2d(32,32,1);self.norm=nn.GroupNorm(1,32)
        self.local=nn.Conv2d(32,32,3,padding=1,groups=32,bias=False)
        self.up=nn.Conv2d(1024,1024,1,bias=False);nn.init.zeros_(self.up.weight)
        self.record=False
    def forward(self,x):
        b,c,h,w=x.shape;g=x.reshape(b*32,32,h,w)
        first=self.norm(g*self.axis(g.mean(3,keepdim=True)).sigmoid()*self.axis(g.mean(2,keepdim=True)).sigmoid())
        raw=self.up((first+F.gelu(self.local(g))).reshape(b,c,h,w))
        d=.15*x.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(d.detach(),x)
        return x+d

class SERes(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(1024,128);self.up=nn.Linear(128,1024,bias=False)
        nn.init.zeros_(self.up.weight);self.record=False
    def forward(self,r):
        raw=self.up(F.gelu(self.down(r.mean(-1)))).unsqueeze(-1)
        d=.15*r.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(d.detach(),r)
        return r+d

def slot_stats(r):
    x=F.normalize(r.float().transpose(1,2),dim=-1)
    gram=x@x.transpose(1,2);off=~torch.eye(4,device=r.device,dtype=torch.bool)
    return gram[:,off].square().mean(1),gram[:,off].mean(1)

@contextmanager
def preserve_bn(module):
    """Recompute with training batch statistics, then undo duplicate buffer updates."""
    buffers=[(m,m.running_mean.clone(),m.running_var.clone(),m.num_batches_tracked.clone()) for m in module.modules() if isinstance(m,nn.BatchNorm2d)]
    try:yield
    finally:
        with torch.no_grad():
            for m,mean,var,count in buffers:
                m.running_mean.copy_(mean);m.running_var.copy_(var);m.num_batches_tracked.copy_(count)

def load_backbone(root,out):
    from torchvision.models import ResNet50_Weights
    url=ResNet50_Weights.IMAGENET1K_V1.url
    cache=Path(torch.hub.get_dir())/'checkpoints'/url.rsplit('/',1)[1]
    if not cache.is_file():raise FileNotFoundError('STOP: offline IMAGENET1K_V1 cache missing: '+str(cache))
    # Force offline state_dict loading, including disabling torchvision's filename hash check.
    state=torch.load(cache,map_location='cpu',weights_only=True)
    def offline(*args,**kwargs):return state
    with patch('torchvision.models._api.load_state_dict_from_url',side_effect=offline):
        model=ResNet('resnet50',pretrained=True,crop_last_block=True,num_unfrozen_blocks=1)
    model.requires_grad_(False).eval().cuda()
    import json
    (out/'weight_source.json').write_text(json.dumps(dict(source=str(cache),weights='ResNet50_Weights.IMAGENET1K_V1',offline=True,hash_checks=False)))
    return model

@torch.no_grad()
def extract(backbone,images):
    assert not backbone.training
    x=backbone.frozen_layers[0](images)
    c1=backbone.frozen_layers[1](x);c2=backbone.frozen_layers[2](c1)
    return c1,c2

class ModularMix(nn.Module):
    def __init__(self,arm,backbone):
        super().__init__()
        self.tail=copy.deepcopy(backbone.unfrozen_layers).requires_grad_(True)
        # Identical RNG order for all shared tensors, including disabled modules.
        a=MSCCF();b=nn.ModuleList([EMARes(),EMARes()])
        head=MixVPR(in_channels=1024,in_h=20,in_w=20,out_channels=1024,mix_depth=4,mlp_ratio=1,out_rows=4)
        c=SERes()
        self.a=a if arm!='arm_base' else None
        self.b=b if arm in ('arm_ab','arm_abc') else None
        self.head=head;self.c=c if arm=='arm_abc' else None
    def slots(self,c1,c2):
        c3=self.tail(c2)
        assert c3.shape[1:]==(1024,20,20)
        x=self.a(c1,c2,c3) if self.a is not None else c3
        if self.b is not None:
            for m in self.b:x=m(x)
        x=self.head.mix(x.flatten(2))
        x=self.head.channel_proj(x.transpose(1,2)).transpose(1,2)
        r=self.head.row_proj(x)
        return self.c(r) if self.c is not None else r
    def aggregate(self,c1,c2):return F.normalize(self.slots(c1,c2).flatten(1),dim=-1)
    def aggregate_with_aux(self,c1,c2):
        r=self.slots(c1,c2)
        return F.normalize(r.flatten(1),dim=-1),slot_stats(r)[0]
    def forward(self,images,backbone):return self.aggregate(*extract(backbone,images))
