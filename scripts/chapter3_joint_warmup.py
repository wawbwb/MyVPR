"""Cold-start tests for residual annealing, optimizer warmup, and EMA."""

from copy import deepcopy
import fcntl
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_deep as deep

online, v6, v7, v3, first, p = deep.online, deep.v6, deep.v7, deep.v3, deep.first, deep.p
OUT = Path("logs/chapter3_joint_v11_warm_seed42")
STEPS, REFRESH = online.STEPS, online.REFRESH
EMA = .995
FINAL_RHO, START_RHO = .025, .08
KEY = "abc_gallery"


class RadialBudget(online.RegionalBudget):
    def __init__(self, tau):
        super().__init__(tau)
        self.final_budget = tau
        self.rho = FINAL_RHO

    def set_rho(self, rho):
        self.rho = rho
        self.budget = self.final_budget * rho / FINAL_RHO

    def forward(self, last, raw):
        tiles = F.adaptive_avg_pool2d(last, 4)
        centered = tiles - tiles.mean(dim=(2, 3), keepdim=True)
        scores = self.scorer(F.normalize(centered.flatten(2).transpose(1, 2), dim=-1))
        weights = 1. + .18 * scores.squeeze(-1).tanh().unflatten(1, (4, 4))
        weight_map = F.interpolate(weights[:, None], size=last.shape[-2:],
                                   mode="bilinear", align_corners=False)
        feature = last.norm(dim=1, keepdim=True)
        weighted = raw * weight_map
        scale = p.norm(feature*raw) / p.norm(feature*weighted).clamp_min(1e-12)
        u = self.gain * weighted * scale[:, None, None, None]
        q = feature * (last.shape[1] ** -.5)
        proposal = self.rho * q * u
        # sqrt(1 + RMS(u)^2) bounds each patch and preserves its channel direction.
        local_limit = self.patch_cap * feature
        local = proposal * torch.rsqrt(1. + u.square().mean(dim=1, keepdim=True))
        local_norm = local.norm(dim=1, keepdim=True)
        limited = local * (local_limit / local_norm.clamp_min(1e-12)).clamp(max=1.)
        input_norm = p.norm(last).clamp_min(1e-12)
        image_norm = p.norm(limited)
        cap = self.budget * input_norm
        result = limited * (cap / image_norm.clamp_min(1e-12)).clamp(max=1.)[:, None, None, None]
        if self.track and torch.is_grad_enabled():
            with torch.no_grad():
                self.telemetry.append(torch.stack(((p.norm(proposal)/input_norm).mean(),
                                                   (p.norm(result)/input_norm).mean(),
                                                   (local_norm>local_limit).float().mean(),
                                                   (image_norm>cap).float().mean(),
                                                   (cap/input_norm).mean())))
        return result


def build(model, tau, warm):
    arm, default_optimizer, guard = deep.online_build(model, tau)
    b = RadialBudget(arm.b.budget).cuda()
    b.load_state_dict(arm.b.state_dict())
    arm.b = b
    if warm:
        with torch.no_grad():
            for branch in arm.a.complement.branches:
                branch.spatial_gate.bias.fill_(1.)
                branch.channel_gate[-1].bias.fill_(1.)
        up = [x for layer in (arm.a.up, *(branch.up for branch in arm.a.complement.branches))
              for x in layer.parameters()]
        ids = {id(x) for x in up}
        rest = [x for x in arm.a.parameters() if id(x) not in ids]
        settings = ((rest, 2e-4, .01), (up, 4e-4, 0.),
                    (arm.b.parameters(), 2e-5, 0.), (arm.c.parameters(), 7e-4, .001))
    else:
        settings = ((arm.a.parameters(), online.RATES[0], .001), (arm.b.parameters(), online.RATES[1], .001),
                    (arm.c.parameters(), online.RATES[2], .001))
    params = [{"params": list(items), "lr": rate, "weight_decay": decay}
              for items,rate,decay in settings]
    optimizer = torch.optim.AdamW(params)
    del default_optimizer
    return arm, optimizer, guard, [rate for _,rate,_ in settings]


def rho_at(step):
    hold = round(.20*STEPS)
    phase = max(0., (step-hold)/(STEPS-hold))
    return FINAL_RHO+(START_RHO-FINAL_RHO)*.5*(1.+math.cos(math.pi*phase))


@torch.no_grad()
def check_budget(arm):
    rho = .025
    arm.b.set_rho(rho)
    f = torch.randn(2,768,7,9,device="cuda")
    raw = torch.randn_like(f)*3.
    actual = arm.b(f, raw)
    assert bool((p.norm(actual) <= rho*p.norm(f)+1e-5).all())
    assert bool((actual.norm(dim=1) <= rho*f.norm(dim=1)+1e-6).all())
    torch.testing.assert_close(F.cosine_similarity(actual,raw,dim=1),
                               torch.ones_like(raw[:,0]),rtol=1e-4,atol=1e-5)
    assert not bool(arm.b(f, torch.zeros_like(raw)).any())


def train(model, trial, bank, schedule, dest, warm):
    arm, opt, guard, rates = trial
    path = dest/"training.pt"
    ema = {k:v.detach().clone() for k,v in arm.state_dict().items()}
    start, history = 0, []
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        start, history = state["step"], state["trace"]
        arm.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        for key in ema:
            ema[key].copy_(state["ema"][key])
    loss_fn = first.VPRLossFunction().cuda()
    for begin in range(start//REFRESH*REFRESH, STEPS, REFRESH):
        plan_path = dest/f"gallery_{begin:04}.json"
        if plan_path.exists():
            plan = v6.read(plan_path)["batches"]
        else:
            assert start <= begin
            arm.b.set_rho(rho_at(begin))
            refs = bank[1][:v3.POOL*4] if not begin else online.gallery(model, arm, bank)
            buckets = online.mine(refs,bank[2][:len(refs)])
            plan = deep.balanced_plan(buckets,schedule,begin)
            mining = dict(errors=[len(x[0]) for x in buckets],
                          target_rows=sum(len(row["targets"]) for row in plan))
            v6.write(plan_path,dict(batches=plan,mining=mining))
            print(dest.name,"gallery",begin,mining,flush=True)
        for step,row in enumerate(plan,begin+1):
            if step<=start:
                continue
            arm.b.set_rho(rho_at(step))
            decay = .25+.75*.5*(1.+math.cos(math.pi*(step-1)/(STEPS-1)))
            warmup = min(1.,step/round(.05*STEPS)) if warm else 1.
            for group,rate in zip(opt.param_groups,rates):
                group["lr"] = rate*decay*warmup
            beta = min(50.,10.+40.*(step-1)/(round(.30*STEPS)-1)) if warm else 50.
            loss_fn.loss_fn.beta = beta
            batch = v3.pack(bank,row["places"])
            if step==1:
                with torch.no_grad():
                    raw = arm.a(v3.cuda_layers(batch[0][0]))
                    baseline_arg = raw/deep.CLIP_KNEE
                    print(dest.name, "initial tanh diagnostic",
                          {"rms_argument": float(baseline_arg.square().mean().sqrt()),
                           "saturated_share": float((baseline_arg.abs()>3.).float().mean())},
                          flush=True)
            report = deep.update(model,(arm,opt,guard),batch,loss_fn,KEY,step,row["targets"])
            if step==1:
                assert all(x>0 for x in report["gradients"])
            with torch.no_grad():
                for k,value in arm.state_dict().items():
                    if value.is_floating_point():
                        ema[k].lerp_(value,1.-EMA)
                    else:
                        ema[k].copy_(value)
            report.update(beta=beta,rho=arm.b.rho,lr=[g["lr"] for g in opt.param_groups])
            history.append(report)
            if step==1 or step%32==0:
                print(dest.name,"step",step,"/",STEPS,report,flush=True)
                v3.save_atomic(path,dict(step=step,trace=history,weights=arm.state_dict(),
                                         optimizer=opt.state_dict(),ema=ema))
    arm.b.set_rho(FINAL_RHO)
    v6.write(dest/"train.json",dict(steps=STEPS,trace=history))
    return arm,ema


@torch.inference_mode()
def evaluate(model, arms, choice):
    ds,tag,template,q,g,truth,*_ = next(p.evaluation.benchmark(*p.DATASETS[choice]))
    path = OUT/f"{tag}.json"
    if path.exists():
        return
    matrices = {name:np.empty_like(template) for name in arms}
    capture = p.public.region.selected_features
    for step,(images,ids) in enumerate(DataLoader(ds,batch_size=2,num_workers=4),1):
        layers = capture(model,images.cuda())
        for name,arm in arms.items():
            matrices[name][ids.numpy()] = first.readout(model,arm,layers)[0].cpu().numpy()
        if step==1 or step%1000==0:
            print(tag,"encoded",int(ids[-1])+1,"/",len(ds),flush=True)
    with np.load(deep.OUT/f"{tag}_hits.npz") as source:
        hits = {"boq": source["boq"], "prior_joint": source[KEY]}
    hits.update({name:p.evaluation.compact_evaluate(matrix[g],matrix[q],truth)[1]
                 for name,matrix in matrices.items()})
    paired = (("prior_joint","radial"),("radial","warm"),("radial","radial_ema"),("warm","warm_ema"))
    result = dict(dataset=tag,queries=len(q),
                  versus_boq={k:p.scores(v,hits["boq"]) for k,v in hits.items()},
                  paired={f"{b}_vs_{a}":p.scores(hits[b],hits[a]) for a,b in paired})
    np.savez_compressed(OUT/f"{tag}_hits.npz",**hits)
    v6.write(path,result)
    print(tag,{k:v["correct"] for k,v in result["versus_boq"].items()},flush=True)


def main():
    os.chdir(ROOT)
    settings = p.public.s
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=settings.budget.GPU or torch.cuda.mem_get_info()[0]<2000*1024**2:
        raise RuntimeError("Need 2000 MiB free after CUDA initialization")
    torch.cuda.set_per_process_memory_fraction(.072)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    recipe = v3.OUT/"recipe.json"
    source_plan = online.long.OUT/"schedule.json"
    src = v3.OUT/"bank"
    bank = (tuple(np.load(src/f"l{k}.npy",mmap_mode="r") for k in (8,10,12)),
            np.load(src/"boq.npy"),np.load(src/"gps.npy"))
    with OUT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        v6.open_contract(OUT,dict(code=v6.code_hash(Path(__file__)),recipe=v6.sha(recipe),
                                  source=v6.sha(source_plan),steps=STEPS,seed=online.SEED,ema=EMA,
                                  deep=v6.code_hash(Path(deep.__file__)),
                                  gallery=v6.code_hash(Path(online.__file__))),resume=True)
        args = settings.rules.settings(True)
        arms = {}
        for name,warm in (("radial",False),("warm",True)):
            model = settings.intervention.complement.make_adapter(settings.rules.author(args),.025)
            model.eval().requires_grad_(False)
            model.fusion_layers = (8,10,12)
            frozen = v6.tensor_hash(model.visual)
            trial = build(model,v6.read(recipe)["tau"],warm)
            check_budget(trial[0])
            dest = OUT/name
            dest.mkdir(exist_ok=True)
            arm,ema = train(model,trial,bank,v6.read(source_plan)["batches"],dest,warm)
            assert frozen==v6.tensor_hash(model.visual)
            arm = arm.eval().cpu()
            arms[name] = arm
            arms[name+"_ema"] = deepcopy(arm)
            arms[name+"_ema"].load_state_dict({k:v.cpu() for k,v in ema.items()})
            del trial,ema
            if not warm:
                del model
            torch.cuda.empty_cache()
        arms = {name:arm.cuda() for name,arm in arms.items()}
        del bank
        for choice in p.DATASETS:
            evaluate(model,arms,choice)


if __name__=="__main__":
    main()
