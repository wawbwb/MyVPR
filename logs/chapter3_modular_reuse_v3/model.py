"""Anchored CCF + post-projection EMA residual + independent QCM."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from src.models.clean_joint_vpr import CleanCRG
from src.models.official_boq import native_feature_layout

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("reuse_v2_qcm",ROOT/"logs/chapter3_modular_reuse_v2/model.py")
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
QCM=previous.QCM


def relative(delta,reference):
    return delta.float().flatten(1).norm(dim=1)/reference.float().flatten(1).norm(dim=1).clamp_min(1e-12)


class AnchoredCCF(CleanCRG):
    def __init__(self):
        super().__init__()
        self.record=False

    def forward(self,layers):
        raw=super().forward(layers)
        last=layers[-1]
        delta=.025*last.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),last.detach())
        return last+delta


class EMARes(nn.Module):
    def __init__(self):
        super().__init__()
        self.axis=nn.Conv2d(24,24,1)
        self.norm=nn.GroupNorm(1,24)
        self.local=nn.Conv2d(24,24,3,padding=1,groups=24,bias=False)
        self.up=nn.Conv2d(384,384,1,bias=False)
        nn.init.zeros_(self.up.weight)
        self.record=False

    def forward(self,x):
        b,c,h,w=x.shape
        grouped=x.reshape(b*16,24,h,w)
        gh=self.axis(grouped.mean(3,keepdim=True)).sigmoid()
        gw=self.axis(grouped.mean(2,keepdim=True)).sigmoid()
        b1=self.norm(grouped*gh*gw)
        b2=F.gelu(self.local(grouped))
        raw=self.up((b1+b2).reshape(b,c,h,w))
        delta=.025*x.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),x.detach())
        return x+delta


class ModularReuse(nn.Module):
    def __init__(self,arm):
        super().__init__()
        flags={"p1_a":(1,0,0),"p1_b":(0,1,0),"p1_ac":(1,0,1),
               "p1_abc":(1,1,1),"p2_ac_loss":(1,0,1)}
        a,b,c=flags[arm]
        neck,spatial,query=AnchoredCCF(),EMARes(),nn.ModuleList(QCM() for _ in range(2))
        self.a=neck if a else None
        self.b=spatial if b else None
        self.c=query if c else None

    def forward(self,images,official):
        dino=official.backbone.dino
        patch=official.backbone.patch_size
        h,w=images.shape[-2]//patch,images.shape[-1]//patch
        layers={}
        with torch.no_grad():
            x=dino.prepare_tokens_with_masks(images)
            for i,block in enumerate(dino.blocks):
                x=block(x)
                if i in (7,9,11):
                    layers[i+1]=x[:,1:].transpose(1,2).reshape(len(x),768,h,w)
        last=layers[12]
        if self.a is not None:last=self.a([layers[k] for k in (8,10,12)])
        agg=official.aggregator
        x=agg.proj_c(native_feature_layout(last))
        if self.b is not None:x=self.b(x)
        tokens=agg.norm_input(x.flatten(2).transpose(1,2))
        values=[]
        for i,block in enumerate(agg.boqs):
            tokens,out,_=block(tokens)
            values.append(out if self.c is None else self.c[i](out))
        return F.normalize(agg.fc(torch.cat(values,1).transpose(1,2)).flatten(1),dim=-1)
