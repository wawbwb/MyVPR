"""Compare gated cross-layer fusion, smooth residual limits, and two C readers."""

from copy import deepcopy
import fcntl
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
from scripts import chapter3_joint_intervention as prior
from scripts.slgd_mid_screen import open_contract
from scripts.train_hcen_vpr import tensor_hash
from scripts.train_slgd import code_hash, read, sha, write
from src.models.chapter3_joint import JointAdapter, RawResidual

v3, first, p = prior.v3, prior.first, prior.p
OUT = Path('logs/chapter3_joint_v6_structure_seed42')
PREVIOUS = prior.OUT
ARMS = {'a': ('a',False,False), 'ab': ('ab',True,False),
        'abc_shared': ('abc',True,True), 'abc_grouped': ('abc',True,True)}
B_WEIGHT = .006
C_WEIGHTS = (.045,.035,.025,.15)


class DepthGatedResidual(RawResidual):
    def __init__(self, source):
        super().__init__(source)
        self.depth_gate = nn.Sequential(nn.Linear(768*3,64),nn.GELU(),nn.Linear(64,2))
        nn.init.normal_(self.depth_gate[-1].weight,std=.005)
        nn.init.zeros_(self.depth_gate[-1].bias)

    def forward(self, layers):
        last = layers[-1]
        batch,_,h,w = last.shape
        context = torch.cat([F.normalize(x.mean((2,3)),dim=1) for x in layers],dim=1)
        gates = .35*self.depth_gate(context).sigmoid()
        early = [last+gates[:,i,None,None,None]*(x-last) for i,x in enumerate(layers[:2])]
        aligned = [proj(norm(x.flatten(2).transpose(1,2))).transpose(1,2).reshape(batch,-1,h,w)
                   for x,proj,norm in zip((*early,last),self.projections,self.norms)]
        y = self.stages[0](aligned[0],aligned[1])
        anchor = self.up(self.stages[1](y,aligned[2]))
        complement,_ = self.complement(layers)
        return anchor+complement


class SmoothBudget(v3.Budget):
    def forward(self, last, raw):
        feature = last.norm(dim=1,keepdim=True)
        rms = feature*(last.shape[1]**-.5)
        proposal = (.025*self.gain)*rms*raw*self.weights(last)
        local_ratio = proposal.norm(dim=1,keepdim=True)/(self.patch_cap*feature).clamp_min(1e-12)
        local = proposal*torch.rsqrt(1.+local_ratio.square())
        upper = self.budget*p.norm(last)
        # Keep the hard image ceiling. Smooth only the per-patch saturation.
        scale = (upper/p.norm(local).clamp_min(1e-12)).clamp(max=1.)
        return local*scale[:,None,None,None]


class BoundedRouter(p.public.c.RegionRouter):
    def __init__(self, channels, blocks, grouped):
        super().__init__(channels,blocks)
        self.grouped = grouped

    def bias(self, regions, query, block, size):
        q = F.normalize(self.query[block](query),dim=-1)
        common = q.mean(dim=1,keepdim=True)
        if self.grouped:
            grouped = q.reshape(len(q),4,q.shape[1]//4,q.shape[2]).mean(2)
            q = .65*grouped+.35*common
        else:
            q = common
        keys = F.normalize(self.key[block](regions),dim=-1)
        limit = .30 if self.grouped else .45
        mask = limit*self.scale[block].tanh()*(q@keys.transpose(1,2))
        mask = F.interpolate(mask.unflatten(2,(4,4)),size=size,mode='bilinear',align_corners=False).flatten(2)
        return mask.repeat_interleave(query.shape[1]//q.shape[1],dim=1)


def build(model,tau):
    torch.manual_seed(v3.SEED)
    a = DepthGatedResidual(model.neck).cpu()
    b = SmoothBudget(tau,8.,True)
    agg = model.visual.aggregator
    router = BoundedRouter(agg.proj_c.in_channels,agg.boqs,False)
    with torch.no_grad():
        router.scale.fill_(.02)
    del model.neck
    variants = {}
    for key,(kind,_,_) in ARMS.items():
        control = deepcopy(b)
        if kind=='a':
            control.scorer=None
        c = deepcopy(router) if kind=='abc' else None
        if c is not None:
            c.grouped = key=='abc_grouped'
        arm = JointAdapter(deepcopy(a),control,c,cross_layer=True).cuda().requires_grad_(True)
        parts = ((arm.a,4e-4),(arm.b,1.2e-3),(arm.c,5e-4 if key=='abc_grouped' else 8e-4))
        groups = [{'params':list(part.parameters()),'lr':lr} for part,lr in parts
                  if part is not None and any(True for _ in part.parameters())]
        variants[key] = (arm,torch.optim.AdamW(groups,weight_decay=.001),False)
    return variants


@torch.inference_mode()
def evaluate(model,arms,choice):
    ds,tag,existing,q,g,truth,*_=next(p.evaluation.benchmark(*p.DATASETS[choice]))
    path=OUT/f'{tag}.json'
    if path.exists():
        return
    values={k:np.empty_like(existing) for k in arms}
    capture=p.public.region.selected_features
    for i,(images,ids) in enumerate(DataLoader(ds,batch_size=2,num_workers=4),1):
        layers=capture(model,images.cuda())
        for k,arm in arms.items():
            values[k][ids.numpy()]=first.readout(model,arm,layers)[0].cpu().numpy()
        if i==1 or i%1000==0:
            print(tag,'encoded',int(ids[-1])+1,'/',len(ds),flush=True)
    with np.load(PREVIOUS/f'{tag}_hits.npz') as f:
        hits={'boq':f['boq'],'previous_common':f['abc_common'],'previous_auxiliary':f['abc']}
    hits.update({k:p.evaluation.compact_evaluate(v[g],v[q],truth)[1] for k,v in values.items()})
    pairs=(('boq','a'),('a','ab'),('ab','abc_shared'),('ab','abc_grouped'),('abc_shared','abc_grouped'))
    report=dict(dataset=tag,queries=len(q),versus_boq={k:p.scores(v,hits['boq']) for k,v in hits.items()},
                paired={b+'_vs_'+a:p.scores(hits[b],hits[a]) for a,b in pairs})
    np.savez_compressed(OUT/f'{tag}_hits.npz',**hits)
    write(path,report)
    print(tag,{k:v['correct'] for k,v in report['versus_boq'].items()},flush=True)


def main():
    os.chdir(ROOT)
    s=p.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=s.budget.GPU or torch.cuda.mem_get_info()[0]<1900*1024**2:
        raise RuntimeError('Need 1900 MiB available after CUDA initialization')
    torch.cuda.set_per_process_memory_fraction(.065)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    recipe=v3.OUT/'recipe.json'
    schedule=PREVIOUS/'schedule.json'
    src=v3.OUT/'bank'
    plan=read(schedule)['batches']
    assert len(plan)==512
    bank=(tuple(np.load(src/f'l{k}.npy',mmap_mode='r') for k in (8,10,12)),np.load(src/'boq.npy'),np.load(src/'gps.npy'))
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        open_contract(OUT,dict(code=code_hash(Path(__file__)),upstream=code_hash(Path(prior.__file__)),
                              recipe=sha(recipe),schedule=sha(schedule),seed=v3.SEED,steps=len(plan),
                              b_weight=B_WEIGHT,c_weights=list(C_WEIGHTS),arms={k:list(v) for k,v in ARMS.items()}),resume=True)
        args=s.rules.settings(True)
        model=s.intervention.complement.make_adapter(s.rules.author(args),.025)
        model.eval().requires_grad_(False)
        model.fusion_layers=(8,10,12)
        frozen=tensor_hash(model.visual)
        trials=build(model,read(recipe)['tau'])
        print('parameter counts',{k:sum(x.numel() for x in t[0].parameters()) for k,t in trials.items()},flush=True)
        prior.OUT,prior.ARMS,prior.B_WEIGHT,prior.C_WEIGHTS = OUT,ARMS,B_WEIGHT,C_WEIGHTS
        prior.train(model,trials,bank,plan)
        assert tensor_hash(model.visual)==frozen
        arms={k:t[0].eval() for k,t in trials.items()}
        del trials,bank
        torch.cuda.empty_cache()
        for choice in p.DATASETS:
            evaluate(model,arms,choice)


if __name__=='__main__':
    main()
