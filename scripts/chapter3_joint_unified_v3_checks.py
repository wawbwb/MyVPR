"""GPU invariants for v3 radial geometry, target-positive protection and cache reuse."""
import fcntl
import json
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from scripts import chapter3_joint_unified_v3 as u
from src.models.conv_residual_ablation import build_model


def main():
    os.chdir(u.ROOT);u.BASE_OUT.mkdir(parents=True,exist_ok=True)
    assert os.environ['CUDA_VISIBLE_DEVICES']==u.p.public.s.budget.GPU
    with Path('/tmp/chapter3_'+os.environ['CUDA_VISIBLE_DEVICES']+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        torch.manual_seed(42)
        a=u.CRG(build_model(nn.Identity(),'rms_tanh',42).neck).cuda()
        layers=tuple(torch.randn(2,768,23,23,device='cuda') for _ in range(3))
        assert not bool(a(layers).any())
        assert all(not bool(stage.conv_mixer.out.weight.any()) for stage in a.stages)
        with torch.no_grad():a.up.weight.normal_(std=.001)
        torch.testing.assert_close(a(layers),a((layers[0].roll(1,1),layers[1].roll(2,1),layers[-1])),rtol=0,atol=0)
        with torch.no_grad():a.complement.branches[0].up.weight.normal_(std=.001)
        assert float((a(layers)-a((layers[0].roll(1,1),layers[1],layers[-1]))).detach().abs().max())>0
        bounds={}
        for grid in (20,23):
            b=u.RBRA(True).cuda();last=torch.randn(2,768,grid,grid,device='cuda')
            torch.testing.assert_close(b.weights(last),torch.ones(2,16,device='cuda'),rtol=0,atol=0)
            raw=torch.zeros_like(last,requires_grad=True)
            delta=b(last,raw);assert not bool(delta.any())
            delta.sum().backward();assert bool(torch.isfinite(raw.grad).all()) and bool(raw.grad.ne(0).any())
            raw=(torch.randn_like(last)*.03).requires_grad_(True)
            delta=b(last,raw)
            cosine=F.cosine_similarity(delta,raw,dim=1)
            assert float(cosine.min())>.99999
            delta.square().sum().backward();assert bool(torch.isfinite(raw.grad).all()) and float(raw.grad.norm())>0
            large=b(last,torch.randn_like(last)*30)
            patch=float((large.norm(dim=1)/last.norm(dim=1)).max().detach())
            image=float((large.flatten(1).norm(dim=1)/last.flatten(1).norm(dim=1)).max().detach())
            assert patch<=.035001 and image<=b.budget(grid)+1e-6
            tiny=torch.randn_like(last)*1e-4
            neutral=b(last,tiny).detach().flatten(1).norm(dim=1)
            with torch.no_grad():b.scorer[-1].weight.normal_(std=4.)
            redistributed=b(last,tiny).detach().flatten(1).norm(dim=1)
            energy_error=float(((redistributed-neutral).abs()/neutral).max())
            assert energy_error<1e-4
            bounds[str(grid)]=dict(patch=patch,image=image,cosine_min=float(cosine.min().detach()),
                zero_gradient_finite=True,low_energy_relative_error=energy_error)
        # q dot target=.500, auxiliary=.900, hardest rival=.438.
        z=torch.zeros(6,12288,device='cuda');z[0,0]=1.
        for i,sim in enumerate((.500,.900,.438,.300,.200),1):
            z[i,0]=sim;z[i,i]=(1.-sim**2)**.5
        ab=z.clone();now=z.clone();now[1,0]=.490;now[1,1]=(1.-.490**2)**.5
        now.requires_grad_(True)
        loss,event=u.c_loss(now,ab,ab,[{}])
        assert event['fix']==0 and abs(event['keep']-.0085)<2e-6 and event['keep_active']
        loss.backward();assert bool(torch.isfinite(now.grad).all())
        out=dict(anchor_L12_only=True,parallel_cross_depth=True,conv_mixer_init_preserved=True,
            radial_bounds=bounds,target_positive_not_masked_by_aux=True,relative_keep_expected=.0085,
            public_data_used=False,encoder_passes=0)
        (u.BASE_OUT/'structural_checks.json').write_text(json.dumps(out,indent=2))
        print('v3 structural checks passed',out,flush=True)

if __name__=='__main__':main()
