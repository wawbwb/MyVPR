"""Shared SMA x4, CCF neck, shared QCR x2. Official modules stay frozen."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from src.models.hcen_ablation import ConvFusion
from src.models.hcen_vpr import FusionStage
from src.models.official_boq import native_feature_layout


class SMA(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Conv2d(768,64,1)
        self.near=nn.Conv2d(64,64,3,padding=1,groups=64,bias=False)
        self.wide=nn.Conv2d(64,64,3,padding=2,dilation=2,groups=64,bias=False)
        self.up=nn.Conv2d(64,768,1,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x,size):
        p=x[:,1:].transpose(1,2).reshape(len(x),768,*size)
        h=self.down(p)
        delta=self.up(F.gelu(self.near(h)+self.wide(h))).flatten(2).transpose(1,2)
        return torch.cat((x[:,:1],x[:,1:]+delta),dim=1)


class CCF(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms=nn.ModuleList(nn.LayerNorm(768) for _ in range(3))
        self.projections=nn.ModuleList(nn.Linear(768,128,bias=False) for _ in range(3))
        self.stages=nn.ModuleList(ConvFusion(FusionStage(128)) for _ in range(2))
        for stage in self.stages:
            stage.spatial=nn.Identity()
            stage.conv_mixer.out.reset_parameters()
        self.up=nn.Conv2d(128,768,1,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,layers,last):
        b,_,h,w=last.shape
        aligned=[p(n(x.flatten(2).transpose(1,2))).transpose(1,2).reshape(b,128,h,w)
                 for x,n,p in zip(layers,self.norms,self.projections)]
        raw=self.up(self.stages[1](self.stages[0](aligned[0],aligned[1]),aligned[2]))
        rms=last.float().square().mean(1,keepdim=True).sqrt().detach()
        return last+.05*rms*raw.tanh()


class QCR(nn.Module):
    def __init__(self):
        super().__init__()
        self.channels=nn.Sequential(nn.Linear(384,64),nn.GELU(),nn.Linear(64,384))
        self.queries=nn.Sequential(nn.Linear(384,64),nn.GELU(),nn.Linear(64,1))
        self.gamma=nn.Parameter(torch.zeros(1,1,384))
    def forward(self,x):
        gc=(self.channels(x.mean(1))+self.channels(x.amax(1))).sigmoid()[:,None]
        gq=self.queries(x).sigmoid()
        return x+self.gamma*(gq*gc*x)


class ModularReuse(nn.Module):
    def __init__(self,arm):
        super().__init__()
        flags={"arm_a":(1,0,0),"arm_b":(0,1,0),"arm_c":(0,0,1),
               "arm_ab":(1,1,0),"arm_abc":(1,1,1)}
        a,b,c=flags[arm]
        # All arms draw the same initial modules before disabling unused ones.
        a_net,b_net,c_net=CCF(),SMA(),QCR()
        self.a=a_net if a else None
        self.b=b_net if b else None
        self.c=c_net if c else None

    def forward(self,images,official):
        dino=official.backbone.dino
        patch=official.backbone.patch_size
        size=(images.shape[-2]//patch,images.shape[-1]//patch)
        with torch.no_grad():
            x=dino.prepare_tokens_with_masks(images)
            for block in dino.blocks[:8]:x=block(x)
            l8=dino.norm(x)[:,1:].transpose(1,2).reshape(len(x),768,*size)
        captured={8:l8}
        for i in range(8,12):
            block=dino.blocks[i]
            if self.b is None:
                with torch.no_grad():x=block(x)
            else:
                def apply(value,block=block):
                    return self.b(block(value),size)
                x=checkpoint(apply,x,use_reentrant=False) if self.training else apply(x)
            if i in (9,11):
                captured[i+1]=dino.norm(x)[:,1:].transpose(1,2).reshape(len(x),768,*size)
        last=x[:,1:].transpose(1,2).reshape(len(x),768,*size)
        if self.a is not None:last=self.a([captured[k] for k in (8,10,12)],last)
        agg=official.aggregator
        if self.c is None:return agg(native_feature_layout(last))[0]
        tokens=agg.norm_input(agg.proj_c(native_feature_layout(last)).flatten(2).transpose(1,2))
        values=[]
        for block in agg.boqs:
            tokens,out,_=block(tokens)
            values.append(self.c(out))
        return F.normalize(agg.fc(torch.cat(values,1).transpose(1,2)).flatten(1),dim=-1)
