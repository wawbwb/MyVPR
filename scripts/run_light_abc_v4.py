"""Preflight -> smoke -> B gate -> C gate -> fresh formal/public, fail closed."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
import argparse
import fcntl
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_light_abc_v4 import OUT, GPU, registry, read, write
from scripts.report_light_abc_v4 import report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(); os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def call(script, *options):
        subprocess.run([sys.executable, '-B', 'scripts/'+script, *options], env=env, check=True)
    def audit(label):
        path = OUT/f'history_{label}.json'
        if path.exists():
            if label != 'before': assert read(path)['matches_before']
        else: call('audit_light_abc_v4.py', '--label', label)
    locations = dict(smoke='smoke', pilot_b='pilot/b_controls', pilot_c='pilot/c_candidate', formal='formal')
    def phase(name):
        path = OUT/locations[name]/'phase_complete.json'
        if path.exists():
            assert args.resume, 'Completed phases require explicit --resume'
            return
        command = ['--phase', name]
        if args.resume and name != 'smoke': command.append('--resume')
        call('train_light_abc_v4.py', *command)
    def status(name, **extra):
        write(OUT/'status.json', dict(phase=name, public_evaluation_allowed=False, **extra))
        report(OUT)
    with (OUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        specification = registry()
        if (OUT/'contract.json').exists(): assert read(OUT/'contract.json') == specification
        else: write(OUT/'contract.json', specification)
        try:
            status('history_baseline'); audit('before')
            if not (OUT/'preflight_checks.json').exists(): call('check_light_abc_v4.py')
            if not (OUT/'gsv_protocol_unit.json').exists(): call('check_light_abc_v4_galleries.py')
            status('smoke'); phase('smoke'); audit('after_smoke')
            status('pilot_b'); phase('pilot_b'); audit('after_b_pilot')
            b = read(OUT/'b_selection.json')
            if not b['passed']:
                status('stopped_b_gate', reason='No spatial B passes all preregistered conditions')
                print('STOPPED: B gate failed; no ABC training and no public data.', flush=True)
                return
            status('pilot_c', selected_b_mode=b['selected_b_mode']); phase('pilot_c'); audit('after_c_pilot')
            c = read(OUT/'c_acceptance.json')
            if not c['passed']:
                status('stopped_c_gate', selected_b_mode=b['selected_b_mode'], reason='ABC fails the independent second gate')
                print('STOPPED: C gate failed; no formal training/public data.', flush=True)
                return
            write(OUT/'status.json', dict(phase='formal', public_evaluation_allowed=True, selected_b_mode=b['selected_b_mode']))
            report(OUT); phase('formal'); audit('after_formal')
            write(OUT/'status.json', dict(phase='complete', public_evaluation_allowed=True, selected_b_mode=b['selected_b_mode']))
            report(OUT); print('FULL V4 PIPELINE COMPLETE', flush=True)
        except Exception as error:
            write(OUT/'failure.json', dict(type=type(error).__name__, message=str(error)))
            raise


if __name__ == '__main__': main()
