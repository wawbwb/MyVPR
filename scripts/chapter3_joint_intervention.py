"""Train A, B, and C together using real region interventions and mined ranking batches."""

import fcntl
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_auxiliary as aux
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import tensor_hash
from scripts.train_slgd import code_hash, read, sha, write

v3, first, p, hard = aux.v3, aux.first, aux.p, aux.hard
OUT = Path('logs/chapter3_joint_v5_intervention_seed42')
ARMS = {'a': ('a', False, False), 'ab': ('ab', True, False),
        'abc': ('abc', True, True), 'abc_common': ('abc', False, False)}
B_WEIGHT = .02
C_WEIGHTS = (.12, .12, .08, .20)
PARTITIONS = ((0, 2), (1, 3))


@torch.no_grad()
def mine_events(ref, coords):
    """Mine cross-view events from frozen official BoQ descriptors on GSV only."""
    local = torch.from_numpy(ref[:4*v3.POOL]).cuda()
    coords = coords[:len(local)]
    places = np.arange(v3.POOL)
    events = []
    original = np.arange(len(local))
    for views in PARTITIONS:
        other = np.setdiff1d(np.arange(4), views)
        q = (places[:, None]*4+other).ravel()
        g = (places[:, None]*4+views).ravel()
        gt = local[torch.from_numpy((q[:, None]//4*4+views)).cuda()]
        pos = (local[q,None]*gt).sum(-1).amax(1).cpu().numpy()
        gallery = local[g]
        for s in range(0,len(q),256):
            qr = q[s:s+256]
            allowed = (first.distance_metres(coords[qr],coords[g])>=50.) & (qr[:,None]//4!=g[None,:]//4)
            assert (allowed.sum(1)>=8).all()
            score = local[qr] @ gallery.T
            values, picks = score.masked_fill(~torch.from_numpy(allowed).cuda(),-torch.inf).topk(8)
            rival = g[picks.cpu().numpy()]//4
            margin = pos[s:s+len(qr)] - values[:,0].cpu().numpy()
            events.extend((int(a),float(m),list(dict.fromkeys(map(int,n))))
                          for a,m,n in zip(qr,margin,rival))
    assert len(events)==len(original)
    return events


def training_schedule(recipe, events):
    """Mix ordinary batches and batches containing four specified ranking events."""
    errors = sorted((row for row in events if row[1]<=0.),key=lambda row:abs(row[1]))
    safe = sorted((row for row in events if row[1]>0.),key=lambda row:row[1])
    rng = np.random.default_rng(v3.SEED+122)
    result = []
    fallback = 0
    for i, row in enumerate(recipe['fit']):
        if i%2==0:
            result.append(dict(places=row, targets=[]))
            continue
        places, targets = [], []
        for use_error in (True, True, False, False):
            source = errors if use_error else safe
            selected = None
            # Prioritize close events and widen only to fill distinct anchor/rival slots.
            for pick in (source[:128], source, safe):
                if selected is not None:
                    break
                for idx in rng.permutation(len(pick)):
                    q, margin, rivals = pick[idx]
                    anchor = q//4
                    avail = [x for x in rivals if x not in places]
                    if anchor not in places and avail:
                        selected = anchor,avail[0],q,margin
                        break
            assert selected is not None
            anchor, rival, q, margin = selected
            targets.append([len(places)*4+q%4,use_error,margin])
            fallback += int(use_error and margin>0.)
            places.extend((anchor,rival))
        assert len(set(places))==8
        result.append(dict(places=places,targets=targets))
    return result,dict(mined_queries=len(events), error_queries=len(errors),
                       correct_queries=len(safe), error_slots_using_near_correct=fallback,
                       forced_batches=sum(bool(r['targets']) for r in result))


def c_masks(labels, coords, queries, directional):
    good,bad = hard.masks(labels,coords)
    if directional:
        index = torch.arange(len(labels),device=labels.device)
        opposite = (queries[:, None]%2)!=(index[None,:]%2)
        good,bad = good[queries]&opposite,bad[queries]&opposite
    else:
        good,bad = good[queries],bad[queries]
    assert bool(good.any(1).all()) and bool(bad.any(1).all())
    return good,bad


def c_auxiliary(z, reference, labels, coords, targets):
    if targets:
        query = torch.tensor([x[0] for x in targets],device=z.device)
        repair_rows = torch.tensor([x[1] for x in targets],device=z.device,dtype=torch.bool)
    else:
        good,bad = hard.masks(labels,coords)
        margin = hard.margin(reference,good,bad)
        query = margin.abs().topk(4,largest=False).indices
        repair_rows = torch.ones_like(query,dtype=torch.bool)
    good,bad = c_masks(labels,coords,query,bool(targets))
    base_scores = reference[query] @ reference.T
    positive = base_scores.masked_fill(~good,-2.).argmax(1)
    old_neg, negative = base_scores.masked_fill(~bad,-2.).topk(3,dim=1)
    old = base_scores.gather(1,positive[:,None]).squeeze(1)-old_neg[:,0]
    valid_neg = old_neg > -1.5
    now_neg = (z[query,None]*z[negative]).sum(2).masked_fill(~valid_neg,-2.)
    now = (z[query]*z[positive]).sum(1)-now_neg.amax(1)
    good_before = old>0.
    repair = F.softplus((.015-now)/.04)[repair_rows].mean()
    guard = (F.relu(old.clamp(max=.035)-now)*good_before).sum()/(.035*good_before.sum().clamp_min(1))
    inflate = (F.relu((now_neg-old_neg).amax(1)-.002)*good_before).sum()/(.035*good_before.sum().clamp_min(1))
    stay = (z[query]-reference[query]).square().sum(1).mean()
    values = (repair,guard,inflate,stay)
    return sum(w*v for w,v in zip(C_WEIGHTS,values)),dict(anchors=len(query), near=int((old.abs()<.10).sum()), wrong=int((old<=0.).sum()))


@torch.no_grad()
def b_examples(model, arm, packed, base, labels, coords, step, targets):
    good,bad = hard.masks(labels,coords)
    margins = hard.margin(base,good,bad)
    selected = [x[0] for x in targets[:2]] if targets else margins.abs().topk(2,largest=False).indices.tolist()
    rng = np.random.default_rng(4817+step)
    f_out, indexes, scores, errors = [], [], [], []
    for anchor in selected:
        layers = tuple(z[anchor%2:anchor%2+1] for z in v3.cuda_layers(packed[anchor//2]))
        f = layers[-1].contiguous()
        feature_norm = f.norm(dim=1,keepdim=True)
        proposal = (.025*arm.b.gain/(f.shape[1]**.5))*feature_norm*arm.a(layers)
        _, actual = arm.features(layers)
        budget = p.norm(actual)
        cells = torch.from_numpy(rng.choice(16,4,replace=False)).cuda()
        h,w = f.shape[-2:]
        cell = (torch.arange(h,device=f.device)//(h//4))[:,None]*4+torch.arange(w,device=f.device)//(w//4)
        mask = cell[None] == cells[:,None,None]
        weights = 1. + 1.5*mask
        limits = first.PATCH_CAP*feature_norm[:,0]
        delta,effective = p.allocate(proposal.expand(4,-1,-1,-1),weights,limits.expand(4,-1,-1),budget.expand(4))
        error = float(((p.norm(delta)-effective).abs()/effective.clamp_min(1e-10)).max())
        assert error < 1e-4 and float((delta.norm(dim=1)-limits).max()) < 1e-6
        transient = (f+delta).contiguous()
        descriptors = torch.cat([model.readout(x) for x in transient.split(2)])
        raw_similarity = descriptors @ base.T
        rank = raw_similarity.masked_fill(~good[anchor],-2.).amax(1)-raw_similarity.masked_fill(~bad[anchor],-2.).amax(1)
        centered = rank-rank.mean()
        # A small floor keeps machine-scale score differences from becoming strong labels.
        normalized = centered/rank.std(unbiased=False).clamp_min(2e-4)
        f_out.append(p.public.region.predictor.regional_features(f))
        indexes.append(cells)
        scores.append(normalized)
        errors.append(error)
    return torch.cat(f_out),torch.stack(indexes),torch.stack(scores),max(errors)


def b_auxiliary(arm, example):
    cells,keys,target,_ = example
    value = arm.b.scorer(cells).squeeze(-1).gather(1,keys)
    return F.mse_loss(value-value.mean(1,keepdim=True),target)


def update(model, trial, batch, loss_fn, key, step, targets):
    arm,opt,_ = trial
    _, enable_b, enable_c = ARMS[key]
    run_b = enable_b and step%8 in (1,6)
    packed,ref,coords,labels = batch
    with torch.no_grad():
        results = [aux.descriptor_pair(model,arm,v3.cuda_layers(chunk),run_b or enable_c)[:2]
                   for chunk in packed]
        output = torch.cat([z for z,_ in results])
        base = (torch.cat([z for _,z in results]) if arm.c is not None else output.detach()) if run_b or enable_c else None
        target_b = b_examples(model,arm,packed,base,labels,coords,step,targets) if run_b else None
    output.requires_grad_(True)
    common = first.objective(output,ref,labels,coords,loss_fn)+v3.light_guard(output,ref,labels,coords)
    grad, = torch.autograd.grad(common,output)
    if enable_c:
        loss_c,c_report = c_auxiliary(output,base,labels,coords,targets)
        c_grad, = torch.autograd.grad(loss_c,output)
        routed=tuple(arm.c.parameters())
    else:
        loss_c,c_report,c_grad,routed = None,None,torch.zeros_like(grad),()
    opt.zero_grad(set_to_none=True)
    bounds = torch.zeros(2,device='cuda')
    for i,(features,dz,dc) in enumerate(zip(packed,grad.split(2),c_grad.split(2))):
        layers = v3.cuda_layers(features)
        z,_,delta = aux.descriptor_pair(model,arm,layers,False)
        if step==1 and i==0:
            torch.testing.assert_close(z,output[:len(z)],rtol=2e-4,atol=2e-6)
        if routed:
            local = torch.autograd.grad(z,routed,grad_outputs=dc,retain_graph=True)
            with torch.no_grad():
                for param,increment in zip(routed,local):
                    if param.grad is None:
                        param.grad=increment.detach()
                    else:
                        param.grad.add_(increment.detach())
                if step==1 and i==0:
                    assert all(x.grad is None for x in (*arm.a.parameters(),*arm.b.parameters()))
        z.backward(dz)
        with torch.no_grad():
            f=layers[-1]
            ratios = (delta.norm(dim=1)/f.norm(dim=1).clamp_min(1e-12)).max()
            whole = (p.norm(delta)/p.norm(f).clamp_min(1e-12)).max()
            bounds = torch.maximum(bounds,torch.stack((ratios,whole)))
    loss_b = b_auxiliary(arm,target_b) if run_b else None
    if loss_b is not None:
        (B_WEIGHT*loss_b).backward()
    assert bool(common.isfinite()) and (loss_b is None or bool(loss_b.isfinite()))
    norm = [float(torch.nn.utils.clip_grad_norm_(g['params'],1.,error_if_nonfinite=True)) for g in opt.param_groups]
    patch,image = bounds.tolist()
    assert patch<=arm.b.patch_cap+1e-6 and image<=arm.b.budget+1e-6
    opt.step()
    return dict(common=float(common.detach()),loss_b=float(loss_b.detach()) if run_b else None,
                intervention_error=target_b[-1] if run_b else None,loss_c=float(loss_c.detach()) if enable_c else None,
                c_events=c_report,gradients=norm,patch=patch,image=image)


def train(model,trials,bank,schedule):
    path=OUT/'training.pt'
    start,trace=0,[]
    if path.exists():
        state=torch.load(path,weights_only=True,map_location='cpu')
        start,trace=state['step'],state['trace']
        for key,(arm,opt,_) in trials.items():
            arm.load_state_dict(state['weights'][key])
            opt.load_state_dict(state['optimizers'][key])
    loss_fn=first.VPRLossFunction().cuda()
    for step,row in enumerate(schedule[start:],start+1):
        batch=v3.pack(bank,row['places'])
        trace.append({name:update(model,trial,batch,loss_fn,name,step,row['targets']) for name,trial in trials.items()})
        if step==1 or step%16==0:
            print('intervention step',step,'/',len(schedule),trace[-1],flush=True)
            v3.save_atomic(path,dict(step=step,trace=trace,weights={k:v[0].state_dict() for k,v in trials.items()},
                                     optimizers={k:v[1].state_dict() for k,v in trials.items()}))
    write(OUT/'train.json',dict(steps=len(schedule),trace=trace))


@torch.inference_mode()
def evaluate(model,arms,choice):
    dataset,tag,archive,q,g,truth,*_=next(p.evaluation.benchmark(*p.DATASETS[choice]))
    path=OUT/f'{tag}.json'
    if path.exists():
        return
    arrays={k:np.empty_like(archive) for k in arms}
    for step,(images,ids) in enumerate(DataLoader(dataset,batch_size=2,num_workers=4),1):
        layers=p.public.region.selected_features(model,images.cuda())
        for k,arm in arms.items():
            arrays[k][ids.numpy()]=first.readout(model,arm,layers)[0].cpu().numpy()
        if step==1 or step%1000==0:
            print(tag,'encoded',int(ids[-1])+1,'/',len(dataset),flush=True)
    with np.load(aux.OUT/f'{tag}_hits.npz') as old:
        hits={'boq':old['boq'],'earlier_abc':old['abc'],'earlier_abc_b_only':old['abc_b_only']}
    hits.update({k:p.evaluation.compact_evaluate(v[g],v[q],truth)[1] for k,v in arrays.items()})
    pairs=(('boq','a'),('a','ab'),('ab','abc'),('abc_common','abc'))
    report=dict(dataset=tag,queries=len(q),versus_boq={k:p.scores(v,hits['boq']) for k,v in hits.items()},
                paired={b+'_vs_'+a:p.scores(hits[b],hits[a]) for a,b in pairs})
    np.savez_compressed(path.with_name(f'{tag}_hits.npz'),**hits)
    write(path,report)
    print(tag,{k:v['correct'] for k,v in report['versus_boq'].items()},flush=True)


def main():
    os.chdir(ROOT)
    s=p.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=s.budget.GPU or torch.cuda.mem_get_info()[0]<1900*1024**2:
        raise RuntimeError('Need 1900 MiB free after CUDA initialization')
    torch.cuda.set_per_process_memory_fraction(.065)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    recipe_path=v3.OUT/'recipe.json'
    recipe=read(recipe_path)
    assert recipe['settings']=='balanced_light_guard' and len(recipe['fit'])==v3.TOTAL_STEPS
    src=v3.OUT/'bank'
    bank=(tuple(np.load(src/f'l{k}.npy',mmap_mode='r') for k in (8,10,12)),np.load(src/'boq.npy'),np.load(src/'gps.npy'))
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        open_contract(OUT,dict(code=code_hash(Path(__file__)),prior=code_hash(Path(aux.__file__)),
                              recipe=sha(recipe_path),bank=sha(src/'complete.json'),seed=v3.SEED,
                              arms={k:list(row) for k,row in ARMS.items()},b=B_WEIGHT,c=list(C_WEIGHTS)),resume=True)
        plan=OUT/'schedule.json'
        if not plan.exists():
            schedule,summary=training_schedule(recipe,mine_events(bank[1],bank[2]))
            write(plan,dict(batches=schedule,mining=summary))
        else:
            saved=read(plan)
            schedule,summary=saved['batches'],saved['mining']
        print('GSV ranking schedule',summary,flush=True)
        args=s.rules.settings(True)
        model=s.intervention.complement.make_adapter(s.rules.author(args),.025)
        model.eval().requires_grad_(False)
        model.fusion_layers=(8,10,12)
        frozen=tensor_hash(model.visual)
        initial=v3.initial_arm(model,recipe['tau'])
        trials={k:v3.build(initial,recipe['settings'],kind) for k,(kind,_,_) in ARMS.items()}
        train(model,trials,bank,schedule)
        assert tensor_hash(model.visual)==frozen
        arms={key:v[0].eval() for key,v in trials.items()}
        del trials,bank,initial
        torch.cuda.empty_cache()
        for choice in p.DATASETS:
            evaluate(model,arms,choice)


if __name__=='__main__':
    main()
