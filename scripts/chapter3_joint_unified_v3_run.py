"""Reproduce v3 GSV pilot, then authorize formal runs only on GSV gate success."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/chapter3_joint_unified_v3'
GPU='GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'


def execute(command,env):
    print('Running',' '.join(command),flush=True)
    result=subprocess.run(command,cwd=ROOT,env=env)
    if result.returncode:
        (OUT/'pipeline_failure.json').write_text(json.dumps(dict(command=command,returncode=result.returncode)))
        raise SystemExit(result.returncode)


def main():
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,CUBLAS_WORKSPACE_CONFIG=':4096:8')
    with (OUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        commands=[
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v3_checks'],
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v3','--prepare-only'],
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v3','--smoke'],
            [sys.executable,'-u','-m','scripts.chapter3_joint_unified_v3','--gsv-pilot'],
        ]
        for command in commands:execute(command,env)
        gate=json.loads((OUT/'pilot_acceptance.json').read_text())
        if not gate['passed']:
            value=dict(phase='GSV-pilot',conditions=gate['conditions'],formal_training_started=False,
                       public_evaluation_started=False,reason='Precommitted GSV acceptance not met')
            (OUT/'pipeline_gsv_gate_failed.json').write_text(json.dumps(value,indent=2))
            print('Stopped before formal/public phase: GSV gate failed',gate['conditions'],flush=True)
            return
        for name,digest in gate['source_manifest'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        execute([sys.executable,'-u','-m','scripts.chapter3_joint_unified_v3'],env)
        (OUT/'pipeline_complete.json').write_text(json.dumps(dict(complete=True,public_evaluated=True)))

if __name__=='__main__':main()
