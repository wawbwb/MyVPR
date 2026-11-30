"""GPU checks for whole-batch auxiliary caps and piecewise C preservation."""
import fcntl
import json
import os
from pathlib import Path
import torch
from torch.nn import functional as F
from scripts import chapter3_joint_unified_v4 as u


def main():
    os.chdir(u.ROOT);u.BASE_OUT.mkdir(parents=True,exist_ok=True)
    assert os.environ['CUDA_VISIBLE_DEVICES']==u.p.public.s.budget.GPU
    with Path('/tmp/chapter3_'+os.environ['CUDA_VISIBLE_DEVICES']+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
        ret=[torch.randn(32,768,device='cuda')*1e-7,torch.randn(32,device='cuda')*1e-6]
        aux=[torch.randn_like(x)*.2 for x in ret]
        capped,factor=u.cap_auxiliary(ret,aux,2)
        assert u.gradient_norm(capped)<=.250001*u.gradient_norm(ret)
        for magnitude in (1e-12,1e-10,1e-8,1e-6,1e-4,1e-2,1.):
            for _ in range(8):
                test_ret=[torch.randn_like(g)*magnitude for g in ret]
                test_aux=[torch.randn_like(g)*.2 for g in ret]
                test_cap,_=u.cap_auxiliary(test_ret,test_aux,2)
                assert u.gradient_norm(test_cap)<=.25*u.gradient_norm(test_ret)+1e-20
        zero=[torch.zeros_like(x) for x in ret]
        ice,_=u.cap_auxiliary(zero,aux,1);off,_=u.cap_auxiliary(zero,aux,2)
        assert u.gradient_norm(ice)<=1.000001e-5 and u.gradient_norm(ice)>0 and u.gradient_norm(off)==0.
        b=u.RBRA(True).cuda();last=torch.randn(2,768,23,23,device='cuda')
        raw=torch.zeros_like(last,requires_grad=True);delta=b(last,raw)
        assert not bool(delta.any());delta.sum().backward();assert bool(torch.isfinite(raw.grad).all()) and raw.grad.norm()>0
        direction=torch.randn_like(last);delta=b(last,direction)
        assert float(F.cosine_similarity(direction,delta,dim=1).min().detach())>.99999
        assert float((delta.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).max().detach())<=.023001
        refs=torch.tensor([.010,.020,.050,.300],device='cuda')
        slack=.0015+.08*(refs-.02).clamp_min(0.)
        torch.testing.assert_close(slack,slack.new_tensor([.0015,.0015,.0039,.0239]),rtol=1e-6,atol=1e-8)
        z=torch.zeros(6,12288,device='cuda');z[0,0]=1.
        for i,sim in enumerate((.5,.9,.438,.3,.2),1):z[i,0]=sim;z[i,i]=(1.-sim**2)**.5
        now=z.clone();now[1,0]=.49;now[1,1]=(1.-.49**2)**.5;now.requires_grad_(True)
        loss,e=u.c_loss(now,z,z,[{}]);expected=.010-(.0015+.08*(.062-.02))
        assert abs(e['keep']-expected)<2e-6 and e['fix']==0.
        loss.backward();assert bool(torch.isfinite(now.grad).all())
        out=dict(full_batch_cap25=True,fp32_boundary_range_checked=True,cap_applied_norm=u.gradient_norm(capped),retrieval_norm=u.gradient_norm(ret),
            first_step_ice_norm=u.gradient_norm(ice),zero_ret_after_step1_zero_aux=True,
            radial_zero_and_direction=True,slack_values=slack.cpu().tolist(),single_target_positive=True,
            new_loss_finite=True,public_data_used=False,backbone_passes=0)
        (u.BASE_OUT/'structural_checks.json').write_text(json.dumps(out,indent=2))
        print('v4 GPU checks passed',out,flush=True)

if __name__=='__main__':main()
