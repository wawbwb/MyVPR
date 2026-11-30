"""Frozen SALAD attribution: CI with MS only, or no CI with ortho .02."""
from pathlib import Path
import json
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from src.models.clean_joint_vpr import CleanCRG
from src.models.aggregators.salad import SALAD,log_optimal_transport


def relative(delta, x):
    return delta.float().flatten(1).norm(dim=1) / x.float().flatten(1).norm(dim=1).clamp_min(1e-12)


class AnchoredCCF(CleanCRG):
    def __init__(self):
        super().__init__()
        self.record = False

    def forward(self, layers):
        raw = super().forward(layers)
        last = layers[-1]
        delta = .25 * last.float().square().mean(1, keepdim=True).sqrt().detach() * raw.tanh()
        if self.record: self.activity = relative(delta.detach(), last)
        return last + delta


class EMARes(nn.Module):
    def __init__(self):
        super().__init__()
        self.axis = nn.Conv2d(24, 24, 1)
        self.norm = nn.GroupNorm(1, 24)
        self.local = nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False)
        self.up = nn.Conv2d(768, 768, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        self.record = False

    def forward(self, x):
        b, c, h, w = x.shape
        grouped = x.reshape(b * 32, 24, h, w)
        gh = self.axis(grouped.mean(3, keepdim=True)).sigmoid()
        gw = self.axis(grouped.mean(2, keepdim=True)).sigmoid()
        b1 = self.norm(grouped * gh * gw)
        b2 = F.gelu(self.local(grouped))
        raw = self.up((b1 + b2).reshape(b, c, h, w))
        delta = .15 * x.float().square().mean(1, keepdim=True).sqrt().detach() * raw.tanh()
        if self.record: self.activity = relative(delta.detach(), x)
        return x + delta


class ClusterInteraction(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(128)
        self.cluster_mix=nn.Linear(64,64)
        self.up=nn.Linear(128,128,bias=False)
        nn.init.zeros_(self.up.weight)
        self.record=False

    def forward(self,clusters):
        h=self.norm(clusters)
        h=F.gelu(self.cluster_mix(h.transpose(1,2)).transpose(1,2))
        raw=self.up(h)
        rms=clusters.float().square().mean(-1,keepdim=True).sqrt().detach()
        delta=.15*rms*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),clusters)
        return clusters+delta


def orthogonal_penalty(normalized_clusters):
    with torch.amp.autocast('cuda',enabled=False):
        x=normalized_clusters.float()
        gram=torch.bmm(x,x.transpose(1,2))
        mask=~torch.eye(64,device=x.device,dtype=torch.bool)
        return gram[:,mask].square().mean(1)


class CARSALAD(nn.Module):
    """Preserve CLS, scoring and transport; alter aggregated raw clusters only."""
    def __init__(self,interaction=True):
        super().__init__()
        self.interaction=ClusterInteraction() if interaction else None

    def forward(self,salad,x,cls_token,return_aux=False):
        f=salad.cluster_features(x).flatten(2)
        p=salad.score(x).flatten(2)
        t=salad.token_features(cls_token)
        p=log_optimal_transport(p,salad.dust_bin,3).exp()[:,:-1,:]
        p=p.unsqueeze(1).repeat(1,salad.cluster_dim,1,1)
        f=f.unsqueeze(2).repeat(1,1,salad.num_clusters,1)
        clusters=(f*p).sum(-1).transpose(1,2)  # B,64,128, before normalization
        enhanced=self.interaction(clusters) if self.interaction is not None else clusters
        normalized=F.normalize(enhanced,p=2,dim=-1)
        # Preserve original channel-major (128,64) flattening order exactly.
        local=normalized.transpose(1,2).flatten(1)
        z=F.normalize(torch.cat((F.normalize(t,p=2,dim=-1),local),-1),p=2,dim=-1)
        return (z,orthogonal_penalty(normalized)) if return_aux else z


class FrozenDinoSalad(nn.Module):
    def __init__(self, arm, backbone):
        super().__init__()
        assert arm in ('arm_base','arm_v1ab_ci','arm_v1ab_ortho002')
        # Instantiate common parts in the same order even when disabled.
        a = AnchoredCCF()
        b = nn.ModuleList([EMARes(), EMARes()])
        salad = SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256, dropout=.3)
        c=CARSALAD(interaction=arm=='arm_v1ab_ci')
        self.a = a if arm!='arm_base' else None
        self.b = b if arm!='arm_base' else None
        self.salad = salad
        self.c=c if arm!='arm_base' else None

    def aggregate(self, l8, l10, l12, cls_token,return_aux=False):
        layers=(l8,l10,l12)
        x = self.a(layers) if self.a is not None else layers[-1]
        if self.b is not None:
            for block in self.b: x = block(x)
        if self.c is None:
            assert not return_aux
            return self.salad((x,cls_token))
        return self.c(self.salad,x,cls_token,return_aux=return_aux)

    def aggregate_with_aux(self,*features):
        return self.aggregate(*features,return_aux=True)

    def forward(self, images, backbone):
        return self.aggregate(*extract(backbone, images))


@torch.no_grad()
def extract(backbone, images):
    assert not backbone.training
    h, w = (s // 14 for s in images.shape[-2:])
    x = backbone.prepare_tokens_with_masks(images)
    layers={}
    for i, block in enumerate(backbone.blocks):
        assert not block.training and all(not p.requires_grad for p in block.parameters())
        x = block(x)
        if i in (7,9):layers[i+1]=x[:,1:].transpose(1,2).reshape(len(x),768,h,w).contiguous()
    x=backbone.norm(x)
    l12=x[:,1:].transpose(1,2).reshape(len(x),768,h,w).contiguous()
    return layers[8],layers[10],l12,x[:,0].contiguous()


def load_backbone(root, out):
    local_source = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
    original = Path.home() / '.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth'
    assert local_source.is_dir(), 'Offline DINO source missing; downloads prohibited'
    assert original.is_file(), 'Original Meta checkpoint required; downloads prohibited'
    def no_network(*args, **kwargs):
        raise RuntimeError('Network access prohibited in this offline experiment')
    with patch('socket.create_connection', side_effect=no_network), patch('torch.hub.download_url_to_file', side_effect=no_network):
        backbone = torch.hub.load(str(local_source), 'dinov2_vitb14', source='local', pretrained=False)
        state = torch.load(original, map_location='cpu', weights_only=True)
        source, provenance = original, 'Local original Meta DINOv2 ViT-B/14 pretrained checkpoint'
        backbone.load_state_dict(state, strict=True)
    (out / 'backbone_source.json').write_text(json.dumps(dict(path=str(source), provenance=provenance,
        local_source=str(local_source), offline=True, hashes=False,
        feature_policy='All12 blocks and final norm frozen/eval/no_grad; raw L8/L10; post-norm L12 and CLS'), indent=2))
    return backbone.requires_grad_(False).eval().cuda()
