"""Explicit detached evaluation only: official/B/C/D, then paired summary.

Uses the sealed final checkpoints and existing development protocol unchanged.
Never updates parameters or accesses Pitts30k-test.
"""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/'.cache/semantic_region_eval_launcher_v1'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def worker():
    with (STATE/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in ('visual','aligned','shuffled'):
            p=ROOT/'logs/semantic_region_v1'/arm
            report=json.loads((p/'summary.json').read_text())
            if not (p/'completed.json').is_file() or not all(report['checks'].values()):
                raise ValueError('Training not successfully completed: '+arm)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',SRP_PHYSICAL_GPU='1',
                 PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
        stages=[]
        for arm in ('official','visual','aligned','shuffled'):
            command=['bash','scripts/run_semantic_region_study.sh','eval','--arm',arm]
            if (ROOT/'logs/semantic_region_v1'/('eval_'+arm)/'contract.json').exists():
                command.append('--resume')
            stages.append(('eval_'+arm,command))
        stages.append(('summary',['bash','scripts/run_semantic_region_study.sh','summary']))
        complete=[]
        for stage,command in stages:
            log=STATE/(stage+'.log')
            progress=dict(phase=stage,pid=os.getpid(),updated_at=now(),
                completed_stages=complete,command=command,log=str(log),physical_gpu=1,
                training_started=False,blind_test_used=False)
            write(STATE/'progress.json',progress)
            print(now(),'START',stage,flush=True)
            with log.open('ab',buffering=0) as stream:
                result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                progress.update(phase='failed',failed_stage=stage,returncode=result.returncode,updated_at=now())
                write(STATE/'progress.json',progress)
                raise RuntimeError(f'{stage} failed; see {log}')
            complete.append(stage)
            print(now(),'DONE',stage,flush=True)
        write(STATE/'progress.json',dict(phase='complete',pid=os.getpid(),updated_at=now(),
            completed_stages=complete,comparison=str(ROOT/'logs/semantic_region_v1/comparison.json'),
            training_started=False,blind_test_used=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not args.evaluate:
        parser.error('Explicit --evaluate required')
    STATE.mkdir(parents=True,exist_ok=True)
    if args.worker:
        worker()
        return
    with (STATE/'.launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior=STATE/'launcher.json'
        if prior.exists():
            previous=json.loads(prior.read_text())
            process=Path('/proc')/str(previous['pid'])/'cmdline'
            if process.exists() and b'launch_semantic_region_eval.py' in process.read_bytes():
                raise RuntimeError(f'Existing evaluator alive: PID {previous["pid"]}')
        command=[sys.executable,str(Path(__file__).resolve()),'--evaluate','--worker']
        with (STATE/'driver.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        record=dict(pid=child.pid,started_at=now(),command=command,physical_gpu=1,
            launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            driver_log=str(STATE/'driver.log'),status=str(STATE/'progress.json'),
            training_started=False,blind_test_used=False)
        write(STATE/'launcher.json',record)
        print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
