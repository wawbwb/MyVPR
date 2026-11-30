"""Stress actual final-norm matching and the confound-excluding selection gates."""
import os
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.light_abc_v2 import LightABCV2,SSBIv2
from src.models.light_abc_v3 import SSBIv3
from src.models.light_abc_v4 import LightABCV4,SSBIv4,B_MODES,SPATIAL_MODES
from scripts import train_light_abc_v4 as task


def main():
    os.chdir(ROOT);torch.set_num_threads(2);assert torch.cuda.is_available()
    fake=SimpleNamespace(proj_c=SimpleNamespace(out_channels=384),boqs=[None,None])
    states={};counts={}
    for mode in B_MODES:
        kind='a' if mode=='none' else 'ab'
        torch.manual_seed(42);model=LightABCV4(fake,kind,mode,42)
        states[mode]=model.state_dict();counts[mode]=model.parameter_counts()
        torch.manual_seed(42);full=LightABCV4(fake,'abc',mode,42)
        counts[mode+'_abc']=full.parameter_counts();assert counts[mode+'_abc']['total']<300000
        torch.manual_seed(42);original=LightABCV2(fake,'abc','c12_bounded').state_dict()
        assert all(torch.equal(v,original[k]) for k,v in full.state_dict().items() if k.startswith(('a.','c.')))
    for name,prefix in [('region_exact','b.spatial_score.'),('budget_only','b.img_head.')]:
        assert all(torch.equal(v,states['region_budget'][k]) for k,v in states[name].items() if k.startswith(prefix))
    assert sum(v.numel() for k,v in states['budget_only'].items() if k.startswith('b.img_head.'))==97
    largest_error=0.;largest_pure_patch=0.;largest_joint_patch=0.
    for grid in (20,23):
        last=torch.randn(3,768,grid,grid,device='cuda')
        original=SSBIv2(spatial=False).cuda();template=SSBIv2(spatial=True)
        for mode in B_MODES:
            b=SSBIv4(mode,template,42).cuda()
            if mode in SPATIAL_MODES:
                head=b.spatial_score.pixel.gate_out if mode=='pixel_exact' else b.spatial_score.region_head[-1]
                torch.nn.init.normal_(head.weight,std=100.)
            for bias in ((-10.,0.,10.) if b.adaptive_budget else (0.,)):
                if b.adaptive_budget:torch.nn.init.constant_(b.img_head[-1].bias,bias)
                control=SSBIv4('budget_only',template,42).cuda() if mode=='region_budget' else None
                if control is not None:control.img_head.load_state_dict(b.img_head.state_dict())
                for amplitude in (0.,.0001,1.,100.):
                    raw=torch.randn_like(last)*amplitude
                    with torch.no_grad():
                        _,out=b(last,raw)
                        if mode=='region_budget':
                            _,ref=control(last,raw);assert torch.equal(out['s_img'],ref['s_img'])
                        elif mode in ('none','pixel_exact','region_exact'):
                            _,ref=original(last,raw)
                        else:
                            _,ref=b(last,raw)
                        if mode=='none':assert torch.equal(out['delta'],ref['delta'])
                        denom=ref['delta'].flatten(1).norm(dim=1)
                        if amplitude:
                            error=float(((out['delta'].flatten(1).norm(dim=1)-denom).abs()/denom).max())
                            assert error<1e-6;largest_error=max(largest_error,error)
                        else:assert out['delta'].count_nonzero()==0
                        patch=float((out['delta'].norm(dim=1)/last.norm(dim=1)).max())
                        if mode=='region_budget':assert patch<.030;largest_joint_patch=max(largest_joint_patch,patch)
                        else:assert patch<.024;largest_pure_patch=max(largest_pure_patch,patch)
                        assert float((out['final_counterfactual_ratio']-1).abs().max())<1e-6
        probe=last.detach().requires_grad_(True);budget=SSBIv4('budget_only',template,42).cuda()
        assert torch.autograd.grad(budget.budget_scale(probe).sum(),probe,allow_unused=True)[0] is None
    base=dict(r1=1505,boundary256_margin=.01,worst10_margin=.001,
              gview0=dict(r1=377),safety_vs_a=dict(rate=.01),safety_vs_budget=dict(rate=.01))
    names=list(task.B_ARMS);summary=dict(grids={str(g):{n:deepcopy(base) for n in ('boq',*names)} for g in (23,20)},
             last128={n:dict(parameters=dict(total=counts[m]['total'])) for n,(_,m,_) in task.B_ARMS.items()})
    summary['grids']['23']['boq']['r1']=1503
    for name in names:summary['grids']['20'][name]['r1']=1503
    for grid in ('23','20'):
        summary['grids'][grid]['ab_budget_only']['boundary256_margin']=.0102
        summary['grids'][grid]['ab_budget_only']['worst10_margin']=.0011
        for n in ('ab_pixel_exact','ab_region_exact'):
            summary['grids'][grid][n].update(boundary256_margin=.0104,worst10_margin=.001)
        summary['grids'][grid]['ab_region_budget'].update(boundary256_margin=.0106,worst10_margin=.00112)
    old_sha,old_read=task.sha,task.read;task.sha=lambda _:'unit-test'
    try:
        assert task.select_b(summary)['selected_b_mode']=='region_budget'
        # Pure candidates may preserve A's1503 even though whole-gallery BoQ has1505 at20.
        assert task.select_b(summary)['candidates']['ab_region_exact']['passed']
        for grid,key,value in [('23','boundary256_margin',.01),('20','boundary256_margin',.01-.0000201),
                               ('23','worst10_margin',.001-.0000501),('20','safety_vs_a',dict(rate=.010001)),
                               ('20','gview0',dict(r1=376))]:
            trial=deepcopy(summary);trial['grids'][grid]['ab_region_exact'][key]=value
            assert not task.select_b(trial)['candidates']['ab_region_exact']['passed'],(grid,key)
        # The joint candidate cannot use an image-budget gain as a spatial gain.
        trial=deepcopy(summary);trial['grids']['23']['ab_region_budget']['boundary256_margin']=.0102
        assert not task.select_b(trial)['candidates']['ab_region_budget']['passed']
        trial=deepcopy(summary);trial['grids']['20']['ab_budget_only']['r1']=1504
        assert not task.select_b(trial)['candidates']['ab_region_budget']['passed']
        trial=deepcopy(summary);trial['grids']['23']['ab_region_budget']['safety_vs_budget']['rate']=.010001
        assert not task.select_b(trial)['candidates']['ab_region_budget']['passed']
        selected=dict(selected_arm='ab_region_exact',selected_b_mode='region_exact')
        task.read=lambda p:selected if str(p).endswith('b_selection.json') else summary
        crow=dict(r1=1505,boundary256_margin=.011,safety_vs_selected_ab=dict(rate=.015),
                  diagnostics=dict(abc_vs_own_ab_cosine_distance=dict(mean=.030)))
        csummary=dict(grids={str(g):dict(abc_pilot=deepcopy(crow)) for g in (23,20)})
        assert task.select_c(csummary)['passed']
        csummary['grids']['20']['abc_pilot']['safety_vs_selected_ab']['rate']=.015001
        assert not task.select_c(csummary)['passed']
    finally:task.sha,task.read=old_sha,old_read
    assert 'src.dataloaders.valid.pittsburgh' not in sys.modules and 'src.dataloaders.valid.mapillary_sls' not in sys.modules
    task.write(task.OUT/'preflight_checks.json',dict(passed=True,parameters=counts,max_operator_final_energy_error=largest_error,
        max_pure_patch=largest_pure_patch,max_joint_patch=largest_joint_patch,
        tests=['same-raw/same-s_img external counterfactual final norms<1e-6, both grids',
               'no extra local bound','97 parameter detached-statistics head','A/C initialization fixed',
               'factorial common-head initialization equal','pure/spatial marginal and both C safety gate boundaries',
               'no public imports,no KL']))
    print('V4 PREFLIGHT PASSED '+str(counts)+' max_final_energy_error='+str(largest_error),flush=True)


if __name__=='__main__':main()
