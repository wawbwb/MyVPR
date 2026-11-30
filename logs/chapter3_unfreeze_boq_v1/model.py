"""Frozen DINO features, independently trainable BoQ, and radius .05 A/B."""
import importlib.util
from pathlib import Path
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from src.models.clean_joint_vpr import CleanCRG
from src.models.official_boq import native_feature_layout

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("modular_v3_structures",ROOT/"logs/chapter3_modular_reuse_v3/model.py")
v3=importlib.util.module_from_spec(spec);spec.loader.exec_module(v3)


class AnchoredCCF(v3.AnchoredCCF):
    def forward(self,layers):
        raw=CleanCRG.forward(self,layers)
        last=layers[-1]
        delta=.05*last.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=v3.relative(delta.detach(),last.detach())
        return last+delta


class EMARes(v3.EMARes):
    def forward(self,x):
        b,c,h,w=x.shape
        grouped=x.reshape(b*16,24,h,w)
        gh=self.axis(grouped.mean(3,keepdim=True)).sigmoid()
        gw=self.axis(grouped.mean(2,keepdim=True)).sigmoid()
        b1=self.norm(grouped*gh*gw)
        b2=F.gelu(self.local(grouped))
        raw=self.up((b1+b2).reshape(b,c,h,w))
        delta=.05*x.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=v3.relative(delta.detach(),x.detach())
        return x+delta


class ModularReuse(nn.Module):
    def __init__(self,arm,teacher):
        super().__init__()
        flags={"arm_boq_ft":(False,False),"arm_boq_a":(True,False),
               "arm_boq_ab":(True,True),"arm_boq_ab_loss":(True,True)}
        a,b=flags[arm]
        neck,spatial=AnchoredCCF(),EMARes()
        self.a=neck if a else None
        self.b=spatial if b else None
        self.c=None
        self.boq=deepcopy(teacher.aggregator).requires_grad_(True)
        assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(self.boq.parameters(),teacher.aggregator.parameters()))

    def forward(self,images,teacher):
        dino=teacher.backbone.dino
        assert not dino.training
        patch=teacher.backbone.patch_size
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
        x=self.boq.proj_c(native_feature_layout(last))
        if self.b is not None:x=self.b(x)
        tokens=self.boq.norm_input(x.flatten(2).transpose(1,2))
        values=[]
        for block in self.boq.boqs:
            tokens,out,_=block(tokens)
            values.append(out)
        return F.normalize(self.boq.fc(torch.cat(values,1).transpose(1,2)).flatten(1),dim=-1)


def optimizer(model):
    groups=[dict(params=list(model.boq.parameters()),lr=1e-5,weight_decay=1e-4,role="boq",base_lr=1e-5)]
    new=[p for part in (model.a,model.b) if part is not None for p in part.parameters()]
    if new:groups.append(dict(params=new,lr=2e-4,weight_decay=1e-3,role="new",base_lr=2e-4))
    return torch.optim.AdamW(groups)


def drift(model,teacher):
    with torch.no_grad():
        reference=dict(teacher.aggregator.named_parameters())
        difference=sum((p.float()-reference[n].float()).square().sum() for n,p in model.boq.named_parameters())
        base=sum(p.float().square().sum() for p in reference.values())
        return (difference/base.clamp_min(1e-30)).sqrt().item()
