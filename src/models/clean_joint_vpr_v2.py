"""Clean joint v2 uses the unchanged CRG/DRA and a radial energy allocation."""
from torch import nn
import torch
from torch.nn import functional as F
from src.models.clean_joint_vpr import CleanCRG, CleanDRA, CleanJointVPR


class CleanRBRAv2(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.score = None
        if spatial:
            self.score = nn.Sequential(nn.Conv2d(768, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
            nn.init.normal_(self.score[-1].weight, std=.01)
            nn.init.zeros_(self.score[-1].bias)

    def forward(self, last, raw):
        norm = last.norm(dim=1, keepdim=True)
        proposal = .20 * norm * (last.shape[1] ** -.5) * raw
        limit = (.025 * norm).clamp_min(1e-12)
        base = proposal * torch.rsqrt(1. + (proposal.norm(dim=1, keepdim=True) / limit).square())
        if self.score is None:
            return base, base
        tiles = F.adaptive_avg_pool2d(last.detach(), (6, 6))
        tiles = F.normalize(tiles - tiles.mean((2, 3), keepdim=True), dim=1)
        logits = .5 * self.score(tiles).tanh()
        weights = (logits.flatten(1).softmax(1) * 36.).reshape_as(logits)
        candidate = base * F.interpolate(weights, last.shape[-2:], mode="bilinear", align_corners=False)
        ref = base.flatten(1).square().sum(1) + 1e-12
        energy = candidate.flatten(1).square().sum(1) + 1e-12
        return candidate * (ref / energy).sqrt()[:, None, None, None], base


class CleanJointVPRv2(CleanJointVPR):
    def __init__(self, agg, kind, mode="shared"):
        nn.Module.__init__(self)
        if kind not in ("a", "ab", "abc") or mode != "shared":
            raise ValueError((kind, mode))
        self.a = CleanCRG()
        self.b = CleanRBRAv2(kind != "a")
        self.c = CleanDRA(agg.boqs, "shared") if kind == "abc" else None