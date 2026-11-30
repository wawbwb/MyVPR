"""Fully frozen offline Meta DINOv2 + SALAD, A/B and contextual C."""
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


class ScoreContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Conv2d(768,768,3,padding=1,groups=768,bias=False)
        self.up=nn.Conv2d(768,768,1,bias=False)
        nn.init.zeros_(self.up.weight)
        self.record=False

    def forward(self,x):
        raw=self.up(F.gelu(self.local(x)))
        delta=.15*x.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),x)
        return x+delta


class ContextAwareSALAD(nn.Module):
    """Only score-input context and token fusion differ from official SALAD."""
    def __init__(self):
        super().__init__()
        self.score_context=ScoreContext()
        self.token_gate=nn.Linear(1536,768)
        self.record=False

    def forward(self,salad,x,cls_token):
        f=salad.cluster_features(x).flatten(2)
        p=salad.score(self.score_context(x)).flatten(2)
        pooled=x.mean((-2,-1))
        alpha=self.token_gate(torch.cat((cls_token,pooled),-1)).sigmoid()
        fused=alpha*cls_token+(1-alpha)*pooled
        if self.record:self.activity=relative((fused-cls_token).detach(),cls_token)
        t=salad.token_features(fused)
        # The original learned scalar dust_bin remains unchanged. Context
        # changes score logits, which can indirectly alter dustbin assignment.
        p=log_optimal_transport(p,salad.dust_bin,3).exp()[:,:-1,:]
        p=p.unsqueeze(1).repeat(1,salad.cluster_dim,1,1)
        f=f.unsqueeze(2).repeat(1,1,salad.num_clusters,1)
        z=torch.cat((F.normalize(t,p=2,dim=-1),F.normalize((f*p).sum(-1),p=2,dim=1).flatten(1)),-1)
        return F.normalize(z,p=2,dim=-1)


class FrozenDinoSalad(nn.Module):
    def __init__(self, arm, backbone):
        super().__init__()
        assert arm in ('arm_base', 'arm_a', 'arm_ab', 'arm_abc')
        # Instantiate common parts in the same order even when disabled.
        a = AnchoredCCF()
        b = nn.ModuleList([EMARes(), EMARes()])
        salad = SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256, dropout=.3)
        c=ContextAwareSALAD()
        self.a = a if arm != 'arm_base' else None
        self.b = b if arm in ('arm_ab', 'arm_abc') else None
        self.salad = salad
        self.c=c if arm=='arm_abc' else None

    def aggregate(self, l8, l10, l12, cls_token):
        layers=(l8,l10,l12)
        x = self.a(layers) if self.a is not None else layers[-1]
        if self.b is not None:
            for block in self.b: x = block(x)
        return self.salad((x, cls_token)) if self.c is None else self.c(self.salad,x,cls_token)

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
