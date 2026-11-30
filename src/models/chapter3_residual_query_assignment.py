"""Residual-to-query assignment for a frozen two-block BoQ readout."""
import torch
from torch import nn
from torch.nn import functional as F
from src.models.official_boq import native_feature_layout


class ResidualQueryAssignment(nn.Module):
    def __init__(self, channels, slots, query_width, hidden=32, steps=12):
        super().__init__()
        self.slots = slots
        self.steps = steps
        self.scores = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(),
                                    nn.Conv2d(hidden, slots + 1, 1))
        self.values = nn.Conv2d(channels, hidden, 1, bias=False)
        self.expand = nn.Linear(hidden, query_width, bias=False)
        nn.init.zeros_(self.expand.weight)

    def assignment(self, features):
        logits = self.scores(features).flatten(2).float()
        cells = logits.size(-1)
        if cells <= self.slots:
            raise ValueError('Assignment needs more patches than BoQ queries')
        mass = logits.new_ones(1, self.slots + 1, 1)
        mass[:, -1] = cells - self.slots
        for _ in range(self.steps):
            logits = logits - logits.logsumexp(dim=2, keepdim=True) + mass.log()
            logits = logits - logits.logsumexp(dim=1, keepdim=True)
        return logits.exp()

    def forward(self, features, residual):
        plan = self.assignment(features)
        values = self.values(residual).flatten(2).transpose(1, 2)
        pooled = plan[:, :-1].to(values.dtype) @ values
        return self.expand(pooled), plan


class ABWithResidualQueries(nn.Module):
    """Frozen A+B experiment path. Only the assignment branch is fitted."""
    def __init__(self, ab):
        super().__init__()
        from scripts.chapter3_overlap_readout import budget, selected_features
        self.ab = ab.requires_grad_(False).eval()
        self.allocate = budget.allocate
        self.select = selected_features
        agg = ab.visual.aggregator
        if len(agg.boqs) != 2:
            raise ValueError('This integration targets the two-block BoQ checkpoint')
        slots, width = agg.boqs[-1].queries.shape[-2:]
        self.c = ResidualQueryAssignment(agg.proj_c.in_channels, slots, width)

    def train(self, mode=True):
        super().train(mode)
        self.ab.eval()
        return self

    def forward(self, images, diagnostics=False):
        with torch.no_grad():
            layers = self.select(self.ab, images)
            last = layers[-1]
            _, _, raw = self.ab.neck(layers)
            residual = self.allocate(last*(1-4e-6),raw,torch.ones_like(raw[:,0]))
            features = (last + residual).contiguous()
            agg = self.ab.visual.aggregator
            x = agg.proj_c(native_feature_layout(features))
            x = agg.norm_input(x.flatten(2).transpose(1,2))
            x, first, _ = agg.boqs[0](x)
            _, second, _ = agg.boqs[1](x)
        correction, plan = self.c(features, residual)
        joined = torch.cat((first,second+correction),dim=1)
        desc = F.normalize(agg.fc(joined.transpose(1,2)).flatten(1),dim=1)
        return (desc,plan,features) if diagnostics else desc
