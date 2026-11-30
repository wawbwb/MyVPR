"""Light single-image VPR adapters: local geometry, spatial injection, query calibration."""
from typing import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from src.models.official_boq import native_feature_layout


def map_norm(x, norm):
    return norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(x)


class MLGA(nn.Module):
    """Cross-depth translation-equivariant local geometry; no attention/gates."""
    def __init__(self, channels=768, dim=64):
        super().__init__()
        self.norm12=nn.LayerNorm(channels);self.norm10=nn.LayerNorm(channels)
        self.proj12=nn.Linear(channels,dim,bias=False);self.proj10=nn.Linear(channels,dim,bias=False)
        self.alpha_10=nn.Parameter(torch.full((dim,),.1))
        self.dw_near=nn.Conv2d(dim,dim,3,padding=1,groups=dim)
        self.dw_wide=nn.Conv2d(dim,dim,3,padding=2,dilation=2,groups=dim)
        self.mix=nn.Conv2d(dim*3,dim,1)
        self.dw_refine=nn.Conv2d(dim,dim,3,padding=1,groups=dim)
        self.norm_out=nn.GroupNorm(8,dim)
        self.up=nn.Conv2d(dim,channels,1,bias=False);nn.init.zeros_(self.up.weight)

    def forward(self,l10,l12):
        if l10.shape!=l12.shape or l12.ndim!=4:raise ValueError('Matched native L10/L12 BCHW maps required')
        b,_,h,w=l12.shape
        z12=self.proj12(self.norm12(l12.flatten(2).transpose(1,2))).transpose(1,2).reshape(b,-1,h,w)
        z10=self.proj10(self.norm10(l10.flatten(2).transpose(1,2))).transpose(1,2).reshape_as(z12)
        z=z12+self.alpha_10.tanh()[None,:,None,None]*(z10-z12)
        mixed=F.gelu(self.mix(torch.cat((z,self.dw_near(z),self.dw_wide(z)),dim=1)))
        h=F.gelu(self.norm_out(z+self.dw_refine(mixed)))
        return self.up(h)


class SSBI(nn.Module):
    """Native-grid spatial gating and common differentiable radial safety bounds."""
    def __init__(self,channels=768,hidden=32,spatial=True,patch_cap=.032,budget=.020):
        super().__init__();self.spatial=spatial;self.patch_cap=patch_cap;self.budget=budget
        if spatial:
            self.norm=nn.LayerNorm(channels)
            self.proj=nn.Conv2d(channels,hidden,1,bias=False)
            self.mix=nn.Conv2d(hidden+3,hidden,1)
            self.local=nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden)
            self.gate_out=nn.Conv2d(hidden,1,1)
            nn.init.zeros_(self.gate_out.weight);nn.init.zeros_(self.gate_out.bias)

    def gate(self,last):
        if not self.spatial:return last.new_ones((len(last),1,*last.shape[-2:]))
        u=self.proj(map_norm(last,self.norm))
        with torch.no_grad():
            homog=F.cosine_similarity(last,last.mean((2,3),keepdim=True),dim=1)[:,None]
            length=last.norm(dim=1,keepdim=True)
            relative=length/length.mean((2,3),keepdim=True).clamp_min(1e-12)
            centered=(u.detach()-u.detach().mean((2,3),keepdim=True)).norm(dim=1,keepdim=True)
        clue=torch.cat((u,homog.detach(),relative.detach(),centered.detach()),dim=1)
        return 2.*self.gate_out(F.gelu(self.local(F.gelu(self.mix(clue))))).sigmoid()

    def forward(self,last,raw):
        g=self.gate(last);norm=last.norm(dim=1,keepdim=True)
        proposal=.25*norm*(last.shape[1]**-.5)*raw*g
        ratio=proposal.norm(dim=1,keepdim=True)/(self.patch_cap*norm).clamp_min(1e-12)
        local=proposal*(1.+ratio.pow(4)).pow(-.25)
        ratio_img=local.flatten(1).norm(dim=1)/(self.budget*last.flatten(1).norm(dim=1)).clamp_min(1e-12)
        delta=local*(1.+ratio_img.pow(4)).pow(-.25)[:,None,None,None]
        return (last+delta).contiguous(),delta,g


class ICQC(nn.Module):
    """Scene-conditioned and query-specific calibration, preserving all queries."""
    def __init__(self,width,blocks=2,rank=24):
        super().__init__();self.width=width;self.rank=rank
        self.scene_norm=nn.LayerNorm(2*width)
        # The input scene is common to both blocks; share just this projection.
        # All query adapters and spatial key/query projections remain block-specific.
        self.scene_proj=nn.Linear(2*width,rank)
        self.q_adapt_down=nn.ModuleList([nn.Linear(width,rank) for _ in range(blocks)])
        self.q_adapt_up=nn.ModuleList([nn.Linear(rank,width) for _ in range(blocks)])
        self.key_down=nn.ModuleList([nn.Conv2d(width,rank,1) for _ in range(blocks)])
        self.key_dwconv=nn.ModuleList([nn.Conv2d(rank,rank,3,padding=1,groups=rank) for _ in range(blocks)])
        self.attn_q_proj=nn.ModuleList([nn.Linear(width,rank) for _ in range(blocks)])
        self.scale=nn.Parameter(torch.zeros(blocks))
        for head in self.q_adapt_up:nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def scene(self,x):
        return self.scene_proj(self.scene_norm(torch.cat((x.mean(1),x.amax(1)),dim=-1)))[:,None]

    def calibrate(self,x,q_base,scene,index,size):
        q=q_base+.15*self.q_adapt_up[index](F.gelu(scene+self.q_adapt_down[index](q_base)))
        feature=x.transpose(1,2).reshape(len(x),self.width,*size)
        keys=self.key_dwconv[index](F.gelu(self.key_down[index](feature))).flatten(2).transpose(1,2)
        keys=F.normalize(keys,dim=-1);query=F.normalize(self.attn_q_proj[index](q),dim=-1)
        bias=.50*self.scale[index].tanh()*(query@keys.transpose(1,2))
        if bias.shape[1]!=q_base.shape[1]:raise RuntimeError('Independent queries were collapsed')
        return q,bias


def frozen_readout(agg,feature):
    return agg(native_feature_layout(feature))[0]


class LightABCVPR(nn.Module):
    """Trainable adapters only; official encoder/BoQ are external frozen modules."""
    def __init__(self,aggregator,kind='abc',channels=768):
        super().__init__()
        if kind not in ('a','ab','abc'):raise ValueError(kind)
        self.kind=kind;self.a=MLGA(channels);self.b=SSBI(channels,spatial=kind!='a')
        width=int(aggregator.proj_c.out_channels)
        self.c=ICQC(width,len(aggregator.boqs)) if kind=='abc' else None

    def features(self,layers):
        l10,l12=(layers[10],layers[12]) if isinstance(layers,Mapping) else layers
        raw=self.a(l10,l12)
        enhanced,delta,gate=self.b(l12,raw)
        return enhanced,dict(raw=raw,delta=delta,gate=gate)

    def forward(self,layers,aggregator,return_aux=False):
        enhanced,details=self.features(layers)
        if self.c is None:
            ab=frozen_readout(aggregator,enhanced)
            return dict(z_ab=ab,z_abc=None,enhanced=enhanced,**details) if return_aux else ab
        # Tokens/encoders are identical for AB and ABC, so share their computation.
        x=aggregator.norm_input(aggregator.proj_c(native_feature_layout(enhanced)).flatten(2).transpose(1,2))
        scene=self.c.scene(x);base_outputs=[];outputs=[];size=enhanced.shape[-2:]
        for i,block in enumerate(aggregator.boqs):
            x=block.encoder(x)
            q0=block.queries.repeat(len(x),1,1)
            q_base=block.norm_q(q0+block.self_attn(q0,q0,q0)[0])
            if return_aux:
                value=block.cross_attn(q_base,x,x)[0];base_outputs.append(block.norm_out(value))
            q,bias=self.c.calibrate(x,q_base,scene,i,size)
            mask=bias[:,None].expand(-1,block.cross_attn.num_heads,-1,-1).flatten(0,1)
            value=block.cross_attn(q,x,x,attn_mask=mask)[0];outputs.append(block.norm_out(value))
        def finish(values):return F.normalize(aggregator.fc(torch.cat(values,dim=1).transpose(1,2)).flatten(1),dim=-1)
        final=finish(outputs)
        return dict(z_ab=finish(base_outputs),z_abc=final,enhanced=enhanced,**details) if return_aux else final

    def forward_images(self,visual,images):
        from src.slgd_layer_protocol import LayerCapture
        capture=LayerCapture(visual.backbone,(10,12))
        try:
            with torch.no_grad():layers,_=capture(images)
        finally:capture.close()
        return self(layers,visual.aggregator)

    def parameter_counts(self):
        parts={name:sum(p.numel() for p in part.parameters() if p.requires_grad)
               for name,part in (('MLGA',self.a),('SSBI',self.b),('ICQC',self.c)) if part is not None}
        return dict(modules=parts,total=sum(parts.values()))
