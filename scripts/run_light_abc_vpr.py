"""One-command smoke -> five fresh 1536-step arms -> fixed public evaluation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONUNBUFFERED='1')
    trainer = str(ROOT/'scripts/train_light_abc_vpr.py')
    if not args.resume:
        subprocess.run([sys.executable, trainer, '--phase', 'smoke'], env=env, check=True)
    command = [sys.executable, trainer, '--phase', 'formal']
    if args.resume: command.append('--resume')
    subprocess.run(command, env=env, check=True)


if __name__ == '__main__': main()
