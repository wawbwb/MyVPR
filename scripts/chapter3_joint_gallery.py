"""Match staged full-gallery mining in a continuous, cold-start ABC run."""

import fcntl
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_long as long

v7, v6, prior, v3, first, p = long.v7, long.v6, long.prior, long.v3, long.first, long.p
OUT = Path("logs/chapter3_joint_v9_gallery_seed42")
STEPS, REFRESH = 768, 256
SEED = 42
RATES = (5e-4, 8e-4, 7e-4)
ARMS = {"abc_gallery": ("abc", False, True)}
BUDGET_MULTIPLIER = 1.15
C_WEIGHTS = (.10, .14, .07, .30)


class GalleryReader(v6.BoundedRouter):
    """Give the existing shared regional mask a wider trainable correction range."""

    def bias(self, regions, query, block, size):
        q = F.normalize(self.query[block](query), dim=-1).mean(1, keepdim=True)
        keys = F.normalize(self.key[block](regions), dim=-1)
        mask = .75 * self.scale[block].tanh() * (q @ keys.transpose(1, 2))
        mask = F.interpolate(mask.unflatten(2, (4, 4)), size=size, mode="bilinear", align_corners=False)
        return mask.flatten(2).expand(-1, query.size(1), -1)


class RegionalBudget(v7.ResidualBudget):
    """Redistribute residual energy within B before applying its fixed safety limits."""

    def __init__(self, tau):
        super().__init__(tau, "fixed")
        self.scorer = nn.Sequential(nn.Linear(768, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.normal_(self.scorer[-1].weight, std=.005)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, last, raw):
        tiles = F.adaptive_avg_pool2d(last, 4)
        centered = tiles - tiles.mean(dim=(2, 3), keepdim=True)
        scores = self.scorer(F.normalize(centered.flatten(2).transpose(1, 2), dim=-1))
        weights = 1. + .18 * scores.squeeze(-1).tanh().unflatten(1, (4, 4))
        weighted = raw * F.interpolate(weights[:, None], size=last.shape[-2:],
                                       mode="bilinear", align_corners=False)
        feature = last.norm(dim=1, keepdim=True)
        scale = p.norm(feature*raw) / p.norm(feature*weighted).clamp_min(1e-12)
        return super().forward(last, weighted*scale[:, None, None, None])


def build(model, tau):
    torch.manual_seed(SEED)
    a = v6.DepthGatedResidual(model.neck)
    del model.neck
    agg = model.visual.aggregator
    c = GalleryReader(agg.proj_c.in_channels, agg.boqs, grouped=False)
    with torch.no_grad():
        c.scale.fill_(.012)
    b = RegionalBudget(tau * BUDGET_MULTIPLIER)
    arm = v6.JointAdapter(a, b, c, cross_layer=True).cuda().requires_grad_(True)
    assert all(x.requires_grad for x in arm.a.parameters())
    groups = [{"params": list(part.parameters()), "lr": rate} for part, rate in zip((a, b, c), RATES)]
    return arm, torch.optim.AdamW(groups, weight_decay=.001), False


@torch.inference_mode()
def gallery(model, arm, bank):
    """Encode the training bank from the current A+B without updating any weights."""
    layers, original, _ = bank
    rows = v3.POOL * 4
    output = np.empty_like(original[:rows])
    for start in range(0, rows, 2):
        features = tuple(torch.from_numpy(layer[start:start+2].copy()).cuda().float() for layer in layers)
        enhanced, _ = arm.features(features)
        output[start:start+2] = model.readout(enhanced).cpu().numpy()
    return output


@torch.inference_mode()
def mine(descriptors, coords):
    """Find close-error and close-correct rows for all ordered view pairs."""
    by_right_view = []
    places = np.arange(v3.POOL)
    for view in range(4):
        ref_ids = places*4+view
        library = torch.from_numpy(descriptors[ref_ids]).cuda()
        query_ids = (places[:, None]*4+np.array([v for v in range(4) if v != view])).ravel()
        positives = np.repeat(places, 3)
        errors, correct = [], []
        for start in range(0, len(query_ids), 128):
            rows = query_ids[start:start+128]
            gt = positives[start:start+128]
            against = torch.from_numpy(descriptors[rows]).cuda()
            valid = first.distance_metres(coords[rows], coords[ref_ids]) >= 50.
            valid[np.arange(len(rows)), gt] = False
            similarity = against @ library.T
            negative, indices = similarity.masked_fill(~torch.from_numpy(valid).cuda(), -torch.inf).topk(8, dim=1)
            margin = (similarity.gather(1, torch.from_numpy(gt[:, None]).cuda()).squeeze(1)
                      - negative[:, 0]).cpu().numpy()
            for q, delta, rivals in zip(rows, margin, indices.cpu().numpy()):
                bucket = errors if delta <= 0. else correct
                bucket.append((int(q), view, float(delta), rivals.tolist()))
        by_right_view.append((sorted(errors, key=lambda x:abs(x[2])),
                              sorted(correct, key=lambda x:abs(x[2]))))
    return by_right_view


def create_plan(buckets, ordinary, begin):
    rng = np.random.default_rng(SEED + 221 + begin)
    rows = []
    for i in range(REFRESH):
        if i % 3 == 0:
            rows.append(dict(places=ordinary[begin+i]["places"], targets=[]))
            continue
        used, targets = [], []
        key = int(rng.integers(4))
        errors, correct = buckets[key]
        for want_error in (True, True, False, False):
            source = errors if want_error else correct
            selection = None
            for options in (source[:96], source, correct):
                for j in rng.permutation(len(options)):
                    q, target_view, margin, rivals = options[j]
                    anchor = q//4
                    negative = next((x for x in rivals if x not in used), None)
                    if anchor not in used and negative is not None:
                        selection = (q, target_view, margin, anchor, negative)
                        break
                if selection is not None:
                    break
            if selection is None:
                raise RuntimeError("Cannot form disjoint gallery pairs")
            q, target_view, margin, anchor, negative = selection
            targets.append([len(used)*4+q%4, target_view, margin])
            used.extend((anchor, negative))
        rows.append(dict(places=used, targets=targets))
    return rows


def gallery_loss(z, reference, labels, coords, targets):
    if not targets:
        return long.hard_objective(z, reference, labels, coords, targets)
    query = torch.tensor([row[0] for row in targets], device=z.device)
    views = torch.tensor([row[1] for row in targets], device=z.device)
    chosen_view = torch.arange(len(z), device=z.device)[None, :] % 4 == views[:, None]
    pos, neg = prior.hard.masks(labels, coords)
    pos, neg = pos[query] & chosen_view, neg[query] & chosen_view
    assert bool(pos.any(1).all()) and bool(neg.any(1).all())
    old, current = reference[query] @ reference.T, z[query] @ z.T
    old_neg = old.masked_fill(~neg, -2.).amax(1)
    current_neg = current.masked_fill(~neg, -2.).amax(1)
    old_margin = old.masked_fill(~pos, -2.).amax(1) - old_neg
    margin = current.masked_fill(~pos, -2.).amax(1) - current_neg
    wrong = old_margin <= 0.
    safe = ~wrong
    # Keep training on narrow positive margins when mining finds only a few errors.
    weight = torch.where(wrong, 1., .25 * torch.exp(-old_margin.clamp_min(0.)/.06))
    fix = (F.softplus((.01-margin)/.025)*weight).sum()/weight.sum().clamp_min(1.)
    protect = (F.relu(old_margin.clamp(max=.035) - margin)*safe).sum()/(.025*safe.sum().clamp_min(1))
    inflate = (F.relu(current_neg-old_neg-.001)*safe).sum()/(.025*safe.sum().clamp_min(1))
    stay = (z[query]-reference[query]).square().sum(1).mean()
    return sum(w*x for w,x in zip(C_WEIGHTS, (fix, protect, inflate, stay))), dict(
        anchors=len(query), near=int((old_margin.abs()<.08).sum()), wrong=int(wrong.sum()),
        protected=int(safe.sum()))


def train(model, trial, bank, ordinary):
    path = OUT/"training.pt"
    arm, optimizer, _ = trial
    complete, history = 0, []
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        complete, history = state["step"], state["trace"]
        arm.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
    loss_fn = first.VPRLossFunction().cuda()
    for begin in range(complete//REFRESH*REFRESH, STEPS, REFRESH):
        plan_path = OUT/f"gallery_{begin:04}.json"
        if plan_path.exists():
            plan = v6.read(plan_path)["batches"]
        else:
            assert complete <= begin, "Cannot rebuild a mining plan after optimizing on it"
            reference = bank[1][:v3.POOL*4] if not begin else gallery(model, arm, bank)
            buckets = mine(reference, bank[2][:len(reference)])
            plan = create_plan(buckets, ordinary, begin)
            diagnostic = dict(errors=[len(x[0]) for x in buckets], correct=[len(x[1]) for x in buckets],
                              target_rows=sum(len(r["targets"]) for r in plan))
            v6.write(plan_path, dict(batches=plan, mining=diagnostic))
            print("gallery refresh", begin, diagnostic, flush=True)
        for index, row in enumerate(plan, begin+1):
            if index <= complete:
                continue
            factor = .25 + .75 * (1.+math.cos(math.pi*(index-1)/(STEPS-1)))/2.
            for group, rate in zip(optimizer.param_groups, RATES):
                group["lr"] = rate*factor
            batch = v3.pack(bank, row["places"])
            report = v7.update(model, trial, batch, loss_fn, "abc_gallery", index, row["targets"])
            if index == 1:
                for name, part in (("anchor", arm.a.stages), ("depth_gate", arm.a.depth_gate),
                                   ("complement", arm.a.complement), ("B", arm.b), ("C", arm.c)):
                    if any(x.requires_grad for x in part.parameters()):
                        assert any(x.grad is not None and bool(x.grad.ne(0).any()) for x in part.parameters()), name
            history.append(dict(abc_gallery=report))
            if index == 1 or index % 16 == 0:
                print("intervention step", index, "/", STEPS, history[-1], flush=True)
                v3.save_atomic(path, dict(step=index, trace=history, weights=arm.state_dict(),
                                          optimizer=optimizer.state_dict()))
    v6.write(OUT/"train.json", dict(steps=STEPS, trace=history))


@torch.inference_mode()
def evaluate(model, arm, choice):
    ds, tag, template, q, g, truth, *_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    path = OUT/f"{tag}.json"
    if path.exists():
        return
    array = np.empty_like(template)
    capture = p.public.region.selected_features
    batch = 4
    for step, (images, ids) in enumerate(DataLoader(ds, batch_size=batch, num_workers=4), 1):
        encoded = None
        if batch == 4:
            try:
                encoded = first.readout(model, arm, capture(model, images.cuda()))[0].cpu()
            except torch.cuda.OutOfMemoryError:
                batch = 2
            if encoded is None:
                torch.cuda.empty_cache()
        if encoded is None:
            encoded = torch.cat([first.readout(model, arm, capture(model, part.cuda()))[0].cpu()
                                 for part in images.split(2)])
        array[ids.numpy()] = encoded.numpy()
        if step == 1 or step % 500 == 0:
            print(tag, "encoded", int(ids[-1])+1, "/", len(ds), flush=True)
    with np.load(v7.OUT/f"{tag}_hits.npz") as old:
        hits = {name: old[name] for name in ("boq", "v5_joint", "v6_joint")}
        hits["v7_joint"] = old["abc"]
    v8 = long.OUT/f"{tag}_hits.npz"
    if v8.exists():
        with np.load(v8) as old:
            hits.update({name: old[name] for name in ("abc_shared", "abc_gated")})
    hits["abc_gallery"] = p.evaluation.compact_evaluate(array[g], array[q], truth)[1]
    report = dict(dataset=tag, queries=len(q),
                  versus_boq={name:p.scores(v, hits["boq"]) for name,v in hits.items()})
    np.savez_compressed(OUT/f"{tag}_hits.npz", **hits)
    v6.write(path, report)
    print(tag, {name:r["correct"] for name,r in report["versus_boq"].items()}, flush=True)


def main():
    os.chdir(ROOT)
    s = p.public.s
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s.budget.GPU or torch.cuda.mem_get_info()[0] < 2100*1024**2:
        raise RuntimeError("Need 2100 MiB free after CUDA initialization")
    torch.cuda.set_per_process_memory_fraction(.072)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    recipe = v3.OUT/"recipe.json"
    plan = long.OUT/"schedule.json"
    src = v3.OUT/"bank"
    bank = (tuple(np.load(src/f"l{k}.npy", mmap_mode="r") for k in (8, 10, 12)),
            np.load(src/"boq.npy"), np.load(src/"gps.npy"))
    with OUT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        v6.open_contract(OUT, dict(code=v6.code_hash(Path(__file__)), recipe=v6.sha(recipe),
                                  upstream=v6.code_hash(Path(long.__file__)), plan=v6.sha(plan),
                                  seed=SEED, steps=STEPS, refresh=REFRESH, lr=list(RATES),
                                  budget_multiplier=BUDGET_MULTIPLIER, c_weights=list(C_WEIGHTS)), resume=True)
        args = s.rules.settings(True)
        model = s.intervention.complement.make_adapter(s.rules.author(args), .025)
        model.eval().requires_grad_(False)
        model.fusion_layers = (8, 10, 12)
        frozen = v6.tensor_hash(model.visual)
        trial = build(model, v6.read(recipe)["tau"])
        prior.ARMS, prior.c_auxiliary = ARMS, gallery_loss
        train(model, trial, bank, v6.read(plan)["batches"])
        assert v6.tensor_hash(model.visual) == frozen
        del bank
        torch.cuda.empty_cache()
        for choice in p.DATASETS:
            evaluate(model, trial[0].eval(), choice)


if __name__ == "__main__":
    main()
