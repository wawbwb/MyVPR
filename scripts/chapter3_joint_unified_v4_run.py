"""GSV-only staged calibration -> B selection -> C gate -> one formal recipe."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/chapter3_joint_unified_v4'
GPU='GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'


def execute(module,env,*args):
    command=[sys.executable,'-u','-m',module,*args]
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
        execute('scripts.chapter3_joint_unified_v4_checks',env)
        execute('scripts.chapter3_joint_unified_v4',env,'--phase','calibrate')
        execute('scripts.chapter3_joint_unified_v4',env,'--phase','smoke')
        execute('scripts.chapter3_joint_unified_v4',env,'--phase','b_screen')
        selection=json.loads((OUT/'b_selection.json').read_text())
        if selection['selected_b_mode'] is None:
            (OUT/'pipeline_gsv_gate_failed.json').write_text(json.dumps(dict(phase='B selection',reason='No gradient-dominant candidate',public_evaluated=False)))
            return
        execute('scripts.chapter3_joint_unified_v4',env,'--phase','c_pilot')
        gate=json.loads((OUT/'pilot_acceptance.json').read_text())
        if not gate['passed']:
            (OUT/'pipeline_gsv_gate_failed.json').write_text(json.dumps(dict(phase='C pilot',conditions=gate['conditions'],public_evaluated=False),indent=2))
            print('GSV gate failed, stopped before formal/public',gate['conditions'],flush=True);return
        for name,digest in gate['source_manifest'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        execute('scripts.chapter3_joint_unified_v4',env,'--phase','formal')
        (OUT/'pipeline_complete.json').write_text(json.dumps(dict(complete=True,public_evaluated=True)))

if __name__=='__main__':main()
