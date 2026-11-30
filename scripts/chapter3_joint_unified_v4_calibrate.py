"""Read-only archived staged calibration on the same GSV cached gallery."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from scripts import chapter3_joint_unified_v4 as u
from scripts.train_slgd import parameter_hash


@torch.inference_mode()
def run(model,bank):
    root=Path('logs/chapter3_abc_locked_322_v1/model')
    paths=[root/x for x in ('a.pt','b.pt','c_continued.pt')]
    output=u.BASE_OUT/'gsv_staged_reference.json'
    if output.exists():
        old=u.legacy.read(output)
        if old.get('available'):
            for name,digest in old['weight_sha256'].items():assert u.legacy.sha(Path(name))==digest
        print('Archived GSV calibration already present',flush=True);return
    if not all(p.exists() for p in paths):
        u.legacy.write(output,dict(available=False,missing=[str(p) for p in paths if not p.exists()],used_for_selection=False));return
    hashes={str(p):u.legacy.sha(p) for p in paths}
    intervention=u.p.public.s.intervention
    policy=intervention.A_POLICY
    stage=intervention.build_adapter(model.visual,policy['seed']).cuda()
    anchor=intervention.ScaledRMSNeck(stage.neck,policy['rho'])
    stage.neck=intervention.AnchoredConditionalNeck(anchor,'b_last_condition',dim=policy['dim'],rank=policy['rank']).cuda()
    state=intervention.complement.load_parameters(stage,root/'a.pt')
    assert state['contract_sha256']==u.legacy.sha(root/'a_contract.json')
    assert parameter_hash(stage)==u.legacy.read(root/'a_summary.json')['final_parameter_sha256']
    stage.eval().requires_grad_(False)
    predictor=nn.Sequential(nn.Linear(768,32),nn.GELU(),nn.Linear(32,1)).cuda().eval()
    predictor.load_state_dict(torch.load(root/'b.pt',weights_only=True,map_location='cpu'))
    weights=torch.load(root/'c_continued.pt',weights_only=True,map_location='cpu')
    agg=model.visual.aggregator;heads={}
    for seed in (42,43,44):
        head=u.p.public.c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
        head.load_state_dict(weights[f'clean_{seed}']);heads[f'abc{seed}']=head
    arrays={name:np.empty((16896,12288),np.float32) for name in ('a','ab',*heads)}
    regional=u.p.public.region
    for begin in range(0,16896,u.MICRO):
        layers=tuple(torch.from_numpy(x[begin:begin+u.MICRO].copy()).cuda().float() for x in bank[23][0])
        last=layers[-1]
        enhanced,_,residual=stage.neck((last,last,last))
        scores=predictor(regional.predictor.regional_features(last)).squeeze(-1)
        region_weights=regional.predictor.multipliers(last[:,:1].cpu(),residual.norm(dim=1,keepdim=True).cpu(),
            scores.cpu(),list(range(begin,begin+len(last))))[1].cuda()
        delta=u.p.public.s.budget.allocate(last*(1.-4e-6),residual,region_weights)
        ab=(last+delta).contiguous()
        out={'a':stage.readout(enhanced.contiguous()),'ab':stage.readout(ab)}
        for name,head in heads.items():out[name]=u.p.public.c.read(agg,ab,head)
        for name,z in out.items():
            assert z.shape[1]==12288 and bool(torch.isfinite(z).all())
            torch.testing.assert_close(z.norm(dim=1),torch.ones(len(z),device='cuda'),rtol=0,atol=1e-6)
            arrays[name][begin:begin+len(z)]=z.cpu().numpy()
        if begin%2048==0:print('staged GSV encoded',begin,'/16896',flush=True)
    reference=u.monitor_reference(bank);near=np.asarray(reference['near_indices']);base=np.asarray(reference['base_margins'])
    result={};margins={}
    for name,array in arrays.items():
        gap,_=u.gallery_margins(array,bank);margins[name]=gap
        result[name]=dict(correct=int((gap>0).sum()),queries=1536,near_margin=float(gap[near].mean()),
            mean_margin=float(gap.mean()),error_margin=float(gap[base<=0].mean()),
            own_remaining_errors=int((gap<=0).sum()),own_error_margin=float(gap[gap<=0].mean()) if (gap<=0).any() else None)
    np.savez_compressed(u.BASE_OUT/'gsv_staged_margins.npz',**margins)
    for p,digest in hashes.items():assert u.legacy.sha(Path(p))==digest
    u.legacy.write(output,dict(available=True,results=result,weight_sha256=hashes,archived_A_arm='b_last_condition',
        C_keys=['clean_42','clean_43','clean_44'],boq=reference['base'],used_for_selection=False,weights_transferred=False,
        error_subset='fixed frozen-BoQ wrong queries',scope='GSV calibration only; archived training may overlap current GSV holdout; not independent generalization proof'))
    print('staged GSV reference',result,flush=True)
