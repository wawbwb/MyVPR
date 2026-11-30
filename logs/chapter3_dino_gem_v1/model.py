"""Offline frozen Meta DINOv2; trained 768-d GeM and orthogonal A/B/C."""
from pathlib import Path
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


class GeM(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor([3.]))

    def forward(self, x):
        # Power and inverse-power stay FP32, including mixed precision training.
        with torch.amp.autocast('cuda', enabled=False):
            p = self.p.float().clamp_min(1e-6)
            return x.float().clamp_min(1e-6).pow(p).mean((-1, -2)).pow(p.reciprocal())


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


class DinoGeM(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in ('arm_base', 'arm_a', 'arm_ab', 'arm_abc')
        # Instantiate common parts in the same order even when disabled.
        a = AnchoredCCF()
        b = nn.ModuleList([EMARes(), EMARes()])
        gem, norm, projection = GeM(), nn.LayerNorm(768), nn.Linear(768, 768)
        c = MSGeM()
        self.a = a if arm != 'arm_base' else None
        self.b = b if arm in ('arm_ab', 'arm_abc') else None
        self.gem, self.norm, self.projection = gem, norm, projection
        self.c = c if arm == 'arm_abc' else None

    def aggregate(self, *layers):
        x = self.a(layers) if self.a is not None else layers[-1]
        if self.b is not None:
            for block in self.b: x = block(x)
        g = self.gem(x)
        if self.c is not None: g = self.c(x, g)
        return F.normalize(self.projection(self.norm(g)).float(), dim=1)

    def forward(self, images, backbone):
        return self.aggregate(*extract(backbone, images))


@torch.no_grad()
def extract(backbone, images):
    assert not backbone.training
    h, w = (s // 14 for s in images.shape[-2:])
    x = backbone.prepare_tokens_with_masks(images)
    layers = []
    for i, block in enumerate(backbone.blocks):
        x = block(x)
        if i in (7, 9, 11):
            layers.append(x[:, 1:].transpose(1, 2).reshape(len(x), 768, h, w).contiguous())
    return tuple(layers)


def load_backbone(root, out):
    local_source = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
    original = Path.home() / '.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth'
    assert local_source.is_dir(), 'Offline DINO source missing; downloads prohibited'
    def no_network(*args, **kwargs):
        raise RuntimeError('Network access prohibited in this offline experiment')
    with patch('socket.create_connection', side_effect=no_network), patch('torch.hub.download_url_to_file', side_effect=no_network):
        backbone = torch.hub.load(str(local_source), 'dinov2_vitb14', source='local', pretrained=False)
        if original.is_file():
            state = torch.load(original, map_location='cpu', weights_only=True)
            source, provenance = original, 'Local original Meta DINOv2 ViT-B/14 pretrained checkpoint'
        else:
            source = root / '.cache/boq_official_v1/dinov2_12288.pth'
            state = torch.load(source, map_location='cpu', weights_only=True)
            if 'state_dict' in state: state = state['state_dict']
            state = {k.removeprefix('backbone.dino.'): v for k, v in state.items() if k.startswith('backbone.dino.')}
            provenance = 'DINOv2 backbone extracted offline from official BoQ package'
        backbone.load_state_dict(state, strict=True)
    (out / 'backbone_source.json').write_text(json.dumps(dict(path=str(source), provenance=provenance,
        local_source=str(local_source), offline=True, hashes=False,
        feature_policy='Raw block outputs 8/10/12; no external final norm, consistent with historical Anchored-CCF inputs'), indent=2))
    return backbone.requires_grad_(False).eval().cuda()
