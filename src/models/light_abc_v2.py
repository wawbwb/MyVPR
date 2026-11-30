"""Independent lightweight v2: post-bound reliability and bounded query paths."""
from typing import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from src.models.light_abc_vpr import MLGA, map_norm, frozen_readout
from src.models.official_boq import native_feature_layout

MODES = ('c1_bounded', 'c2_scene_bias', 'c12_bounded')


class SSBIv2(nn.Module):
    def __init__(self, channels=768, hidden=32, spatial=True):
        super().__init__()
        self.spatial = spatial; self.patch_cap = .036; self.budget = .022
        if spatial:
            self.norm = nn.LayerNorm(channels)
            self.proj = nn.Conv2d(channels, hidden, 1, bias=False)
            self.mix = nn.Conv2d(hidden+3, hidden, 1)
            self.local = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
            self.gate_out = nn.Conv2d(hidden, 1, 1)
            nn.init.normal_(self.gate_out.weight, std=.01)
            nn.init.zeros_(self.gate_out.bias)

    def gate(self, last):
        if not self.spatial:
            return last.new_full((len(last), 1, *last.shape[-2:]), .5)
        u = self.proj(map_norm(last, self.norm))
        with torch.no_grad():
            homog = F.cosine_similarity(last, last.mean((2, 3), keepdim=True), dim=1)[:, None]
            length = last.norm(dim=1, keepdim=True)
            relative = length/length.mean((2, 3), keepdim=True).clamp_min(1e-12)
            centered = (u.detach()-u.detach().mean((2, 3), keepdim=True)).norm(dim=1, keepdim=True)
        features = torch.cat((u, homog, relative, centered), dim=1)
        return self.gate_out(F.gelu(self.local(F.gelu(self.mix(features))))).sigmoid()

    def forward(self, last, raw):
        g = self.gate(last); norm = last.norm(dim=1, keepdim=True)
        proposal = .25*norm*(last.shape[1]**-.5)*raw
        ratio = proposal.norm(dim=1, keepdim=True)/(.036*norm).clamp_min(1e-12)
        bounded = proposal*(1+ratio.pow(4)).pow(-.25)
        local = bounded*g
        image_ratio = local.flatten(1).norm(dim=1)/(.022*last.flatten(1).norm(dim=1)).clamp_min(1e-12)
        image_scale = (1+image_ratio.pow(4)).pow(-.25)
        delta = local*image_scale[:, None, None, None]
        details = dict(raw=raw, gate=g, delta=delta, v_bounded=bounded, image_scale=image_scale)
        return (last+delta).contiguous(), details


class ICQCv2(nn.Module):
    def __init__(self, width, blocks=2, rank=24, mode='c12_bounded'):
        super().__init__()
        if mode not in MODES: raise ValueError(mode)
        self.mode = mode; self.width = width; self.rank = rank
        self.use_c1 = mode != 'c2_scene_bias'; self.use_c2 = mode != 'c1_bounded'
        self.eps_q = .025; self.bias_cap = .25
        self.scene_norm = nn.LayerNorm(2*width)
        self.scene_proj = nn.Linear(2*width, rank)
        # Construct the same union in every mode, then remove inactive paths.
        # Common C1/C2 weights consequently have identical seed42 initialization.
        self.q_adapt_down = nn.ModuleList([nn.Linear(width, rank) for _ in range(blocks)])
        self.q_adapt_up = nn.ModuleList([nn.Linear(rank, width) for _ in range(blocks)])
        for layer in self.q_adapt_up:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        self.key_down = nn.ModuleList([nn.Conv2d(width, rank, 1) for _ in range(blocks)])
        self.key_dwconv = nn.ModuleList([nn.Conv2d(rank, rank, 3, padding=1, groups=rank) for _ in range(blocks)])
        self.attn_q_proj = nn.ModuleList([nn.Linear(width, rank) for _ in range(blocks)])
        self.scene_q_mod = nn.ModuleList([nn.Linear(rank, rank) for _ in range(blocks)])
        self.image_gate = nn.ModuleList([nn.Linear(rank, 1) for _ in range(blocks)])
        for layer in self.image_gate:
            nn.init.normal_(layer.weight, std=.01); nn.init.zeros_(layer.bias)
        self.scale = nn.Parameter(torch.zeros(blocks))
        if not self.use_c1:
            del self.q_adapt_down, self.q_adapt_up
        if not self.use_c2:
            del self.key_down, self.key_dwconv, self.attn_q_proj
            del self.scene_q_mod, self.image_gate, self.scale

    def scene(self, x):
        return self.scene_proj(self.scene_norm(torch.cat((x.mean(1), x.amax(1)), dim=-1)))[:, None]

    def calibrate(self, x, q_base, scene, index, size):
        q = q_base
        if self.use_c1:
            raw = .15*self.q_adapt_up[index](F.gelu(scene+self.q_adapt_down[index](q_base)))
            q_norm = q_base.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ratio = raw.norm(dim=-1, keepdim=True)/(.025*q_norm)
            q = q_base+raw*(1+ratio.pow(4)).pow(-.25)
        relative = (q-q_base).norm(dim=-1)/q_base.norm(dim=-1).clamp_min(1e-12)
        bias = None
        if self.use_c2:
            feature = x.transpose(1, 2).reshape(len(x), self.width, *size)
            keys = self.key_dwconv[index](F.gelu(self.key_down[index](feature))).flatten(2).transpose(1, 2)
            keys = F.normalize(keys, dim=-1)
            route = F.normalize(self.attn_q_proj[index](q)+self.scene_q_mod[index](scene), dim=-1)
            image_gate = self.image_gate[index](scene.squeeze(1)).sigmoid()[:, None]
            bias = .25*self.scale[index].tanh()*image_gate*(route@keys.transpose(1, 2))
            assert bias.shape[1] == q_base.shape[1]
        return q, bias, relative


class LightABCV2(nn.Module):
    def __init__(self, aggregator, kind='abc', c_mode='c12_bounded'):
        super().__init__()
        if kind not in ('a', 'ab', 'abc'): raise ValueError(kind)
        self.kind = kind; self.c_mode = c_mode if kind == 'abc' else None
        self.a = MLGA(); self.b = SSBIv2(spatial=kind != 'a')
        self.c = ICQCv2(aggregator.proj_c.out_channels, len(aggregator.boqs), mode=c_mode) if kind == 'abc' else None

    def features(self, layers):
        l10, last = (layers[10], layers[12]) if isinstance(layers, Mapping) else layers
        enhanced, details = self.b(last, self.a(l10, last))
        return enhanced, details

    def c_readout(self, enhanced_for_c, agg):
        x = agg.norm_input(agg.proj_c(native_feature_layout(enhanced_for_c)).flatten(2).transpose(1, 2))
        scene = self.c.scene(x); outputs = []; shifts = []; bias_max = []
        for index, block in enumerate(agg.boqs):
            x = block.encoder(x)
            q0 = block.queries.repeat(len(x), 1, 1)
            q_base = block.norm_q(q0+block.self_attn(q0, q0, q0)[0])
            q, bias, relative = self.c.calibrate(x, q_base, scene, index, enhanced_for_c.shape[-2:])
            mask = None if bias is None else bias[:, None].expand(-1, block.cross_attn.num_heads, -1, -1).flatten(0, 1)
            output = block.cross_attn(q, x, x, attn_mask=mask)[0]
            outputs.append(block.norm_out(output)); shifts.append(relative)
            if bias is not None: bias_max.append(bias.abs().max())
        z = F.normalize(agg.fc(torch.cat(outputs, 1).transpose(1, 2)).flatten(1), dim=-1)
        return z, dict(query_relative_shift=torch.stack(shifts, 1),
                       attention_bias_max=torch.stack(bias_max).max() if bias_max else z.new_zeros(()))

    def forward(self, layers, aggregator, return_aux=False):
        enhanced, details = self.features(layers)
        ab = frozen_readout(aggregator, enhanced) if return_aux or self.c is None else None
        if self.c is None:
            return dict(z_ab=ab, z_abc=None, enhanced=enhanced, **details) if return_aux else ab
        # True feature-level STE. The unscaled AB readout and scaled C readout
        # are in one graph, with exactly one backward/optimizer update.
        enhanced_for_c = enhanced.detach()+.15*(enhanced-enhanced.detach())
        abc, c_details = self.c_readout(enhanced_for_c, aggregator)
        return dict(z_ab=ab, z_abc=abc, enhanced=enhanced, enhanced_for_c=enhanced_for_c,
                    **details, **c_details) if return_aux else abc

    def parameter_counts(self):
        parts = {name: sum(p.numel() for p in module.parameters() if p.requires_grad)
                 for name, module in [('MLGA', self.a), ('SSBI', self.b), ('ICQC', self.c)] if module is not None}
        return dict(modules=parts, total=sum(parts.values()))

    def forward_images(self, visual, images):
        from src.slgd_layer_protocol import LayerCapture
        capture = LayerCapture(visual.backbone, (10, 12))
        try:
            with torch.no_grad(): layers, _ = capture(images)
        finally: capture.close()
        return self(layers, visual.aggregator)
