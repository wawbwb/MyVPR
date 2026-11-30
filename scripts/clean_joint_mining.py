"""GPS-valid multi-similarity loss and model-specific full-city mining."""
import numpy as np
import torch
from torch.nn import functional as F
from pytorch_metric_learning import losses, miners
from scripts.train_light_abc_v3 import haversine


class Objective:
    def __init__(self):
        self.miner = miners.MultiSimilarityMiner()
        self.ms = losses.MultiSimilarityLoss(alpha=1., beta=50., base=0.)

    def branch(self, z, ref, labels, positive, negative):
        with torch.no_grad():
            # The upstream miner's two exact inequalities, with GPS exclusions
            # applied before extrema, including for positive-pair selection.
            s = self.miner.distance(z, z)
            max_neg = s.masked_fill(~negative, -torch.inf).amax(1, keepdim=True)
            min_pos = s.masked_fill(~positive, torch.inf).amin(1, keepdim=True)
            pairs = (*torch.where(positive & (s - self.miner.epsilon < max_neg)),
                     *torch.where(negative & (s + self.miner.epsilon > min_pos)))
        ms = self.ms(z, labels, pairs)
        valid = positive | negative
        assert valid.any(1).all()
        reference = ref.detach()
        target = ((reference @ reference.T) / .07).masked_fill(~valid, -torch.inf).softmax(1)
        log_p = ((z @ z.T) / .07).masked_fill(~valid, -torch.inf).log_softmax(1)
        # At excluded coordinates both distributions are zero. Replacing only
        # their log input AFTER normalization avoids the undefined 0*(-inf).
        kd = F.kl_div(log_p.masked_fill(~valid, 0.), target, reduction="batchmean")
        return ms + .15*kd, dict(ms=ms.item(), kd=kd.item())

    def __call__(self, output, ref, labels, pos, neg):
        ab, metrics = self.branch(output["z_ab"], ref, labels, pos, neg)
        if output["z_abc"] is None:
            return ab, {"ab": metrics}
        abc, second = self.branch(output["z_abc"], output["z_ab"].detach(), labels, pos, neg)
        return .5*ab + .5*abc, {"ab": metrics, "abc": second}


def read_maps(bank, indices):
    return tuple(torch.from_numpy(np.array(x[indices], copy=True)).cuda().float() for x in bank[0])


@torch.no_grad()
def city_features(model, agg, bank, frozen):
    total = 4096*4
    if model is None:
        return torch.from_numpy(np.array(frozen[:total], copy=True)).cuda()
    values = torch.empty(total, 12288, device="cuda")
    model.eval()
    for start in range(0, total, 16):
        maps = read_maps(bank, slice(start, start+16))
        values[start:start+16] = model(maps, agg)
    model.train()
    return values


@torch.no_grad()
def plan_batches(model, agg, bank, frozen, seed, block):
    values = city_features(model, agg, bank, frozen).reshape(4096, 4, -1)
    gps = bank[1][:16384].reshape(4096, 4, 2)
    gallery = values[:, 0].contiguous()
    margins, rivals, views = [], [], []
    for start in range(0, 4096, 64):
        ids = torch.arange(start, start+64, device="cuda")
        query = values[start:start+64, 1:].reshape(192, -1)
        scores = (query @ gallery.T).reshape(64, 3, 4096)
        dist = haversine(gps[start:start+64, 1:].reshape(-1, 2), gps[:, 0])
        legal = torch.from_numpy(dist >= 50).cuda().reshape_as(scores)
        row = torch.arange(64, device="cuda")
        positive = scores[row, :, ids]
        legal[row, :, ids] = False
        scores.masked_fill_(~legal, -torch.inf)
        gaps = positive - scores.amax(2)
        gap, view = gaps.min(1)
        worst = scores[row, view]
        assert (worst.isfinite().sum(1) >= 16).all()
        ordered = worst.argsort(dim=1, descending=True, stable=True)[:, :16]
        margins.append(gap.cpu().numpy())
        rivals.append(ordered.cpu().numpy())
        views.append(view.cpu().numpy()+1)
    margin, rival, hardest_view = map(np.concatenate, (margins, rivals, views))
    assert np.isfinite(margin).all()
    logits = -np.clip(margin.astype(np.float64), -.2, .5)/.05
    weights = np.exp(logits-logits.max())
    weights /= weights.sum()
    rng = np.random.default_rng(np.random.SeedSequence([seed, block]))
    batches, ranks = [], []
    for _ in range(256):
        anchors = rng.choice(4096, 8, replace=False, p=weights).tolist()
        used = set(anchors)
        others = []
        for a in anchors:
            rank, n = next((i, int(n)) for i,n in enumerate(rival[a]) if int(n) not in used)
            used.add(n)
            others.append(n)
            ranks.append(rank+1)
        assert len(used) == 16
        batches.append(anchors+others)
    return dict(batches=batches, margins=margin, rivals=rival, hardest_view=hardest_view,
                ranks=np.asarray(ranks), weights=weights)
