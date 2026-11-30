"""Single-image CleanCRG, energy-preserving CleanRBRA and query-preserving CleanDRA."""
from collections.abc import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from src.models.conditional_complement import ConditionalComplement
from src.models.hcen_ablation import ConvFusion
from src.models.hcen_vpr import FusionStage
from src.models.light_abc_vpr import frozen_readout
from src.models.official_boq import native_feature_layout


class CleanCRG(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(768) for _ in range(3))
        self.projections = nn.ModuleList(nn.Linear(768, 128, bias=False) for _ in range(3))
        self.stages = nn.ModuleList(ConvFusion(FusionStage(128)) for _ in range(2))
        for stage in self.stages:
            stage.spatial = nn.Identity()  # Same simplified CRG anchor as unified v2.
            stage.conv_mixer.out.reset_parameters()
        self.up = nn.Conv2d(128, 768, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        self.complement = ConditionalComplement(768, 128, 32)

    def forward(self, layers):
        last = layers[-1]
        tokens = last.flatten(2).transpose(1, 2)
        aligned = [proj(norm(tokens)).transpose(1, 2).reshape(len(last), 128, *last.shape[-2:])
                   for proj, norm in zip(self.projections, self.norms)]
        first = self.stages[0](aligned[0], aligned[1])
        addition, _ = self.complement(layers)
        return self.up(self.stages[1](first, aligned[2])) + addition


class CleanRBRA(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.score = None
        if spatial:
            self.score = nn.Sequential(nn.Conv2d(768, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
            nn.init.normal_(self.score[-1].weight, std=.01)
            nn.init.zeros_(self.score[-1].bias)

    def forward(self, last, raw):
        rms = last.norm(dim=1, keepdim=True) * (last.shape[1] ** -.5)
        base = .025 * rms * raw.tanh()
        if self.score is None:
            return base, base
        tiles = F.adaptive_avg_pool2d(last.detach(), (6, 6))
        tiles = F.normalize(tiles - tiles.mean((2, 3), keepdim=True), dim=1)
        logits = self.score(tiles).tanh()
        weights = (logits.flatten(1).softmax(1) * 36).reshape_as(logits)
        candidate = base * F.interpolate(weights, last.shape[-2:], mode="bilinear", align_corners=False)
        energies = [x.flatten(1).square().sum(1) + 1e-12 for x in (base, candidate)]
        return candidate * (energies[0] / energies[1]).sqrt()[:, None, None, None], base


def region_pool(feature):
    # Adaptive pooling uses overlapping bins for 23x23. Explicit means also
    # support deterministic CUDA backward to the joint feature.
    h, w = feature.shape[-2:]
    rows = []
    for y in range(4):
        cells = []
        for x in range(4):
            cell = feature[:, :, y*h//4:((y+1)*h+3)//4, x*w//4:((x+1)*w+3)//4]
            cells.append(cell.mean((-1, -2)))
        rows.append(torch.stack(cells, -1))
    return torch.stack(rows, -2)


class CleanDRA(nn.Module):
    def __init__(self, blocks, mode):
        super().__init__()
        if mode not in ("shared", "query_specific"):
            raise ValueError(mode)
        self.mode = mode
        self.project = nn.Conv2d(768, 64, 1)
        self.local = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        self.context = nn.TransformerEncoderLayer(64, 4, 128, dropout=0., batch_first=True, norm_first=True)
        self.query = nn.ModuleList(nn.Linear(b.queries.shape[-1], 64, bias=False) for b in blocks)
        self.key = nn.ModuleList(nn.Linear(64, 64, bias=False) for _ in blocks)
        self.scale = nn.Parameter(torch.zeros(len(blocks)))

    def forward(self, feature, agg):
        projected = self.project(region_pool(feature))
        regions = self.context((projected + F.gelu(self.local(projected))).flatten(2).transpose(1, 2))
        x = agg.norm_input(agg.proj_c(native_feature_layout(feature)).flatten(2).transpose(1, 2))
        outputs = []
        for i, block in enumerate(agg.boqs):
            x = block.encoder(x)
            q0 = block.queries.repeat(len(x), 1, 1)
            q_base = block.norm_q(q0 + block.self_attn(q0, q0, q0)[0])
            query = F.normalize(self.query[i](q_base), dim=-1)
            if self.mode == "shared":
                query = query.mean(1, keepdim=True)
            keys = F.normalize(self.key[i](regions), dim=-1)
            scores = self.scale[i].tanh() * (query @ keys.transpose(1, 2))
            bias = F.interpolate(scores.unflatten(-1, (4, 4)), feature.shape[-2:],
                                 mode="bilinear", align_corners=False).flatten(2)
            mask = bias[:, None].expand(-1, block.cross_attn.num_heads, q_base.shape[1], -1).flatten(0, 1)
            outputs.append(block.norm_out(block.cross_attn(q_base, x, x, attn_mask=mask)[0]))
        return F.normalize(agg.fc(torch.cat(outputs, 1).transpose(1, 2)).flatten(1), dim=1)


class CleanJointVPR(nn.Module):
    def __init__(self, agg, kind, mode=None):
        super().__init__()
        assert kind in ("a", "ab", "abc")
        self.a = CleanCRG()
        self.b = CleanRBRA(spatial=kind != "a")
        self.c = CleanDRA(agg.boqs, mode) if kind == "abc" else None

    def forward(self, layers, agg, return_aux=False):
        if isinstance(layers, Mapping):
            layers = tuple(layers[k] for k in (8, 10, 12))
        last = layers[-1]
        raw = self.a(layers)
        delta, base = self.b(last, raw)
        enhanced = last + delta
        ab = frozen_readout(agg, enhanced) if return_aux or self.c is None else None
        abc = None
        if self.c is not None:
            via = enhanced.detach() + .10 * (enhanced - enhanced.detach())
            abc = self.c(via, agg)
        if return_aux:
            return dict(z_ab=ab, z_abc=abc, raw=raw, base=base, delta=delta)
        return abc if self.c is not None else ab
