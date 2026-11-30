"""Offline Meta DINOv2 FT2 plus Signed-GeM, unchanged A/B and split C."""
from pathlib import Path
from copy import deepcopy
import json
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from src.models.clean_joint_vpr import CleanCRG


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


class SignedGeM(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor([3.]))

    def forward(self, x):
        # Exact requested signed-power mean; powers remain FP32 under AMP.
        with torch.amp.autocast('cuda', enabled=False):
            p = self.p.float().clamp(1., 6.)
            x = x.float()
            pooled = (x.sign() * x.abs().clamp_min(1e-6).pow(p)).mean((-1, -2))
            return pooled.sign() * pooled.abs().clamp_min(1e-6).pow(p.reciprocal())


class MSGeM(nn.Module):
    def __init__(self):
        super().__init__()
        self.region = nn.Linear(768, 192)
        self.gate = nn.Linear(1536, 768)

    def forward(self, x, global_value):
        # Row-major spatial order: TL, TR, BL, BR; four 192-d regions = 768.
        regions = F.adaptive_avg_pool2d(x, 2).flatten(2).transpose(1, 2)
        g2 = self.region(regions).flatten(1)
        alpha = self.gate(torch.cat((global_value, g2), 1)).sigmoid()
        return alpha * global_value + (1 - alpha) * g2


class DinoSGem(nn.Module):
    def __init__(self, arm, backbone):
        super().__init__()
        assert arm in ('arm_base', 'arm_a', 'arm_ab', 'arm_abc_struct', 'arm_abc_full')
        # Only independent, trainable copies of the last two blocks and norm
        # belong to this student. The shared front ten blocks stay outside it.
        self.tail = nn.ModuleDict({str(i): deepcopy(backbone.blocks[i]).requires_grad_(True) for i in (10, 11)})
        self.final_norm = deepcopy(backbone.norm).requires_grad_(True)
        # Instantiate common parts in the same order even when disabled.
        a = AnchoredCCF()
        b = nn.ModuleList([EMARes(), EMARes()])
        gem, norm, projection = SignedGeM(), nn.LayerNorm(768), nn.Linear(768, 768)
        c = MSGeM()
        self.a = a if arm != 'arm_base' else None
        self.b = b if arm in ('arm_ab', 'arm_abc_struct', 'arm_abc_full') else None
        self.gem, self.norm, self.projection = gem, norm, projection
        self.c = c if arm in ('arm_abc_struct', 'arm_abc_full') else None

    def aggregate(self, *layers):
        x = self.a(layers) if self.a is not None else layers[-1]
        if self.b is not None:
            for block in self.b: x = block(x)
        g = self.gem(x)
        if self.c is not None: g = self.c(x, g)
        return F.normalize(self.projection(self.norm(g)).float(), dim=1)

    def forward(self, images, backbone):
        return self.from_prefix(*extract_prefix(backbone, images))

    def from_prefix(self, l8, tokens10, h, w):
        l10 = tokens10[:, 1:].transpose(1, 2).reshape(len(tokens10), 768, h, w)
        x = tokens10
        for block in self.tail.values(): x = block(x)
        x = self.final_norm(x)
        l12 = x[:, 1:].transpose(1, 2).reshape(len(x), 768, h, w)
        return self.aggregate(l8, l10, l12)


@torch.no_grad()
def extract_prefix(backbone, images):
    assert not backbone.training
    h, w = (s // 14 for s in images.shape[-2:])
    x = backbone.prepare_tokens_with_masks(images)
    l8 = None
    for i, block in enumerate(backbone.blocks[:10]):
        assert not block.training and all(not p.requires_grad for p in block.parameters())
        x = block(x)
        if i == 7:
            l8 = x[:, 1:].transpose(1, 2).reshape(len(x), 768, h, w).contiguous()
    return l8, x.detach(), h, w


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
        feature_policy='L8/L10 raw frozen anchors; trainable blocks[10:12] followed by trainable official norm for L12'), indent=2))
    return backbone.requires_grad_(False).eval().cuda()
