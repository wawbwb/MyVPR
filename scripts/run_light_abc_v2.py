"""One entry point; never reaches public evaluation unless GSV gate passes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
import argparse
from pathlib import Path
import subprocess
import fcntl
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_light_abc_v2 import OUT, GPU, registry, read, write, sha
from scripts.report_light_abc_v2 import report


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
        else: call('audit_light_abc_v2.py', '--label', label)
    def phase(name):
        path = OUT/name/'phase_complete.json'
        if path.exists():
            assert args.resume, 'Existing completed phase; explicitly use --resume'
            return
        command = ['--phase', name]
        if args.resume and name != 'smoke': command += ['--resume']
        call('train_light_abc_v2.py', *command)
    with (OUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = registry()
        if (OUT/'contract.json').exists(): assert read(OUT/'contract.json') == spec
        else: write(OUT/'contract.json', spec)
        audit('before')
        if not (OUT/'preflight_checks.json').exists(): call('check_light_abc_v2.py')
        write(OUT/'status.json', dict(phase='smoke', public_access=False))
        phase('smoke'); audit('after_smoke')
        write(OUT/'status.json', dict(phase='pilot', public_access=False))
        phase('pilot'); audit('after_pilot')
        selection = read(OUT/'selection.json')
        if not selection['passed']:
            write(OUT/'status.json', dict(phase='stopped_after_pilot', public_access=False,
                  reason='No candidate meets all preregistered GSV conditions'))
            report(OUT)
            print('PIPELINE STOPPED: GSV gate failed; no formal training/public evaluation.', flush=True)
            return
        write(OUT/'status.json', dict(phase='formal', selected_c_mode=selection['selected_c_mode'], public_access=False))
        phase('formal'); audit('after_formal')
        write(OUT/'status.json', dict(phase='complete', selected_c_mode=selection['selected_c_mode'], public_access=True,
                                      contract_sha256=sha(OUT/'contract.json')))
        report(OUT)
        print('FULL V2 PIPELINE COMPLETE', flush=True)


if __name__ == '__main__': main()
