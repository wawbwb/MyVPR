"""GPU structural checks and reproducible prepare -> smoke -> final pipeline."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/chapter3_joint_unified_v2'
GPU='GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'


def structural_checks():
    import torch
    from torch import nn
    from scripts import chapter3_joint_unified_v2 as u
    from src.models.conv_residual_ablation import build_model
    if torch.cuda.mem_get_info()[0]<900*1024**2:raise RuntimeError("Need 900MiB for structural probe")
    torch.cuda.set_per_process_memory_fraction(.04)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    source=build_model(nn.Identity(),'rms_tanh',42).neck
    a=u.CRG(source).cuda()
    layers=tuple(torch.randn(2,768,23,23,device='cuda') for _ in range(3))
    assert not bool(a(layers).any())
    assert all(not bool(stage.conv_mixer.out.weight.any()) for stage in a.stages)
    with torch.no_grad():a.up.weight.normal_(std=.001)
    first=a(layers);last=layers[-1]
    second=a((layers[0]+1,layers[1]-1,last))
    torch.testing.assert_close(first,second,rtol=0,atol=0)
    with torch.no_grad():a.complement.branches[0].up.weight.normal_(std=.001)
    assert float((a(layers)-a((layers[0].roll(1,1),layers[1],last))).abs().max())>0
    bounds={}
    for grid in (20,23):
        b=u.RBRA(True).cuda();x=torch.randn(2,768,grid,grid,device='cuda')
        torch.testing.assert_close(b.weights(x),torch.ones(2,16,device='cuda'),rtol=0,atol=0)
        raw=torch.zeros_like(x,requires_grad=True)
        delta=b(x,raw)
        assert not bool(delta.any())
        delta.sum().backward();assert bool(torch.isfinite(raw.grad).all()) and bool(raw.grad.ne(0).any())
        with torch.no_grad():b.scorer[-1].weight.normal_(std=5.)
        delta=b(x,torch.randn_like(x)*50.)
        patch=float((delta.norm(dim=1)/x.norm(dim=1)).max())
        image=float((delta.flatten(1).norm(dim=1)/x.flatten(1).norm(dim=1)).max())
        assert patch<=.035001 and image<=b.budget(grid)+1e-6
        bounds[str(grid)]=dict(patch=patch,image=image,budget=b.budget(grid))
    # Isolate loss masks with constructed unit vectors. Fix must ignore all safe rows.
    device='cuda';z=torch.randn(8*6,12288,device=device);z=torch.nn.functional.normalize(z,dim=1)
    rows=z.reshape(8,6,-1);rows[:,1]=rows[:,0];rows[:,2]=rows[:,0]
    z=rows.flatten(0,1).detach().requires_grad_(True)
    loss,events=u.c_loss(z,z.detach(),z.detach(),[{}]*8)
    assert events['wrong']==0 and events['fix']==0.
    loss.backward();assert bool(torch.isfinite(z.grad).all())
    result=dict(anchor_L12_only=True,parallel_cross_depth=True,conv_mixer_zero_output=True,
        budget_bounds=bounds,zero_B_identity=True,safe_queries_excluded_from_fix=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'structural_checks.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-prepare-pid',type=int)
    parser.add_argument('--checks-only',action='store_true')
    args=parser.parse_args()
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,CUBLAS_WORKSPACE_CONFIG=':4096:8')
    os.environ.update(CUDA_VISIBLE_DEVICES=GPU,CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if args.checks_only:
        with Path('/tmp/chapter3_'+GPU+'.lock').open('a') as physical_lock:
            fcntl.flock(physical_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            structural_checks()
        return
    with (OUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.wait_prepare_pid:
            print('Waiting for existing GSV preparation',args.wait_prepare_pid,flush=True)
            path=Path(f'/proc/{args.wait_prepare_pid}/cmdline')
            while path.exists():
                command=path.read_bytes()
                if b'chapter3_joint_unified_v2' not in command or b'--prepare-only' not in command:break
                time.sleep(5)
        commands=[
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v2','--prepare-only'],
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v2_run','--checks-only'],
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v2','--smoke'],
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v2'],
        ]
        for command in commands:
            print('Running',' '.join(command),flush=True)
            completed=subprocess.run(command,cwd=ROOT,env=env)
            if completed.returncode:
                (OUT/'pipeline_failure.json').write_text(json.dumps(dict(command=command,returncode=completed.returncode)))
                raise SystemExit(completed.returncode)
        (OUT/'pipeline_complete.json').write_text(json.dumps(dict(complete=True)))

if __name__=='__main__':main()
