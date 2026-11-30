"""Independent SMA x4 and QCM x2; same frozen-official CCF as v1."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from src.models.hcen_ablation import ConvFusion
from src.models.hcen_vpr import FusionStage
from src.models.official_boq import native_feature_layout


def relative(delta,reference):
    return delta.float().flatten(1).norm(dim=1)/reference.float().flatten(1).norm(dim=1).clamp_min(1e-12)


class SMA(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Conv2d(768,64,1)
        self.near=nn.Conv2d(64,64,3,padding=1,groups=64,bias=False)
        self.wide=nn.Conv2d(64,64,3,padding=2,dilation=2,groups=64,bias=False)
        self.up=nn.Conv2d(64,768,1,bias=False)
        nn.init.zeros_(self.up.weight)
        self.record=False

    def forward(self,x,size):
        p=x[:,1:].transpose(1,2).reshape(len(x),768,*size)
        h=self.down(p)
        raw=self.up(F.gelu(self.near(h)+self.wide(h)))
        rms=p.float().square().mean(1,keepdim=True).sqrt().detach()
        delta=.0125*rms*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),p.detach())
        delta=delta.flatten(2).transpose(1,2)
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
        self.record=False

    def forward(self,layers,last):
        b,_,h,w=last.shape
        aligned=[p(n(x.flatten(2).transpose(1,2))).transpose(1,2).reshape(b,128,h,w)
                 for x,n,p in zip(layers,self.norms,self.projections)]
        raw=self.up(self.stages[1](self.stages[0](aligned[0],aligned[1]),aligned[2]))
        rms=last.float().square().mean(1,keepdim=True).sqrt().detach()
        delta=.05*rms*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),last.detach())
        return last+delta


class QCM(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(384)
        self.down=nn.Linear(384,64)
        self.query_mix=nn.Linear(64,64)
        self.up=nn.Linear(64,384,bias=False)
        nn.init.zeros_(self.up.weight)
        self.record=False

    def forward(self,x):
        h=self.down(self.norm(x))
        h=h+F.gelu(self.query_mix(h.transpose(1,2)).transpose(1,2))
        raw=self.up(F.gelu(h))
        rms=x.float().square().mean(-1,keepdim=True).sqrt().detach()
        delta=.025*rms*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),x.detach())
        return x+delta


class ModularReuse(nn.Module):
    def __init__(self,arm):
        super().__init__()
        flags={"arm_a":(1,0,0),"arm_b":(0,1,0),"arm_c":(0,0,1),
               "arm_ab":(1,1,0),"arm_abc":(1,1,1)}
        a,b,c=flags[arm]
        a_net=CCF()
        b_net=nn.ModuleList(SMA() for _ in range(4))
        c_net=nn.ModuleList(QCM() for _ in range(2))
        self.a=a_net if a else None
        self.b=b_net if b else None
        self.c=c_net if c else None
        assert self.b is None or len({p.data_ptr() for m in self.b for p in m.parameters()})==sum(len(list(m.parameters())) for m in self.b)
        assert self.c is None or len({p.data_ptr() for m in self.c for p in m.parameters()})==sum(len(list(m.parameters())) for m in self.c)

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
                def apply(value,block=block,adapter=self.b[i-8]):
                    return adapter(block(value),size)
                x=checkpoint(apply,x,use_reentrant=False) if self.training else apply(x)
            if i in (9,11):
                captured[i+1]=dino.norm(x)[:,1:].transpose(1,2).reshape(len(x),768,*size)
        last=x[:,1:].transpose(1,2).reshape(len(x),768,*size)
        if self.a is not None:last=self.a([captured[k] for k in (8,10,12)],last)
        agg=official.aggregator
        if self.c is None:return agg(native_feature_layout(last))[0]
        tokens=agg.norm_input(agg.proj_c(native_feature_layout(last)).flatten(2).transpose(1,2))
        values=[]
        for i,block in enumerate(agg.boqs):
            tokens,out,_=block(tokens)
            values.append(self.c[i](out))
        return F.normalize(agg.fc(torch.cat(values,1).transpose(1,2)).flatten(1),dim=-1)
