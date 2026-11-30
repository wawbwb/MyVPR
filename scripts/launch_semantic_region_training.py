"""Explicit, detached serial launcher for the authorized SSRP three-arm study.

No evaluation or test-set access. No implicit invocation: --allow-training is
required. Each owned stage gets --resume only if its contract already exists.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/'.cache/semantic_region_launcher_v1'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def worker():
    import fcntl
    import yaml
    with (STATE/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = yaml.safe_load((ROOT/'config/semantic_region_study.yaml').read_text())
        stages = [ ('preflight', ['preflight'], None),
                   ('plan', ['plan'], ROOT/config['plan']),
                   ('cache', ['cache'], ROOT/config['teacher_cache']) ]
        for arm in ('visual', 'aligned', 'shuffled'):
            stages.append(('smoke_'+arm, ['smoke','--arm',arm,'--allow-training'],
                           ROOT/config['runs']/('smoke_'+arm)))
        for arm in ('visual', 'aligned', 'shuffled'):
            stages.append(('train_'+arm, ['train','--arm',arm,'--allow-training'],
                           ROOT/config['runs']/arm))
        completed = []
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='1', SRP_PHYSICAL_GPU='1',
                           PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        # Preserve the known VPR environment when the wrapper executes `python`.
        environment['PATH'] = str(Path(sys.executable).parent)+os.pathsep+environment.get('PATH','')
        for name, arguments, output in stages:
            command = ['bash', 'scripts/run_semantic_region_study.sh', *arguments]
            if output is not None and (output/'contract.json').exists():
                command.append('--resume')
            log = STATE/(name+'.log')
            status = dict(phase=name,pid=os.getpid(),updated_at=now(),completed_stages=completed,
                          command=command,log=str(log),physical_gpu=1,automatic_evaluation=False)
            print(now(), 'START', name, flush=True)
            write(STATE/'progress.json',status)
            with log.open('ab', buffering=0) as stream:
                result = subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                status.update(phase='failed',failed_stage=name,returncode=result.returncode,updated_at=now())
                write(STATE/'progress.json',status)
                raise RuntimeError(f'{name} failed: see {log}')
            completed.append(name)
            print(now(), 'DONE', name, flush=True)
        write(STATE/'progress.json',dict(phase='complete',pid=os.getpid(),updated_at=now(),
              completed_stages=completed,training_complete=True,evaluation_started=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-training',action='store_true')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.allow_training:
        parser.error('Explicit --allow-training is required; this launches real updates')
    STATE.mkdir(parents=True,exist_ok=True)
    if args.worker:
        worker()
        return
    # Hold a separate launch lock while checking the existing process and PID.
    import fcntl
    with (STATE/'.launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launcher = STATE/'launcher.json'
        if launcher.exists():
            previous = json.loads(launcher.read_text())
            process = Path('/proc')/str(previous['pid'])/'cmdline'
            if process.exists() and b'launch_semantic_region_training.py' in process.read_bytes():
                raise RuntimeError(f'Launcher already alive: PID {previous["pid"]}')
        command = [sys.executable,str(Path(__file__).resolve()),'--allow-training','--worker']
        with (STATE/'driver.log').open('ab',buffering=0) as log:
            child = subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,
                                     stderr=subprocess.STDOUT,start_new_session=True)
        record = dict(pid=child.pid,started_at=now(),command=command,physical_gpu=1,
                      driver_log=str(STATE/'driver.log'),status=str(STATE/'progress.json'))
        write(launcher,record)
        print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
