"""Prepare GSV data, select RBRA LR on GSV, and train the final matrix."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"logs/chapter3_joint_unified_v1"

def main():
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    environment=os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
    environment["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    commands=[
        [sys.executable,"-u","scripts/chapter3_joint_unified.py","--prepare-only"],
        [sys.executable,"-u","-m","scripts.chapter3_joint_unified_bscreen"],
        [sys.executable,"-u","-m","scripts.chapter3_joint_unified_selected"],
    ]
    with (OUTPUT/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (OUTPUT/"pipeline.log").open("a",buffering=1) as log:
            for command in commands:
                log.write("Running "+" ".join(command)+"\n")
                subprocess.run(command,cwd=ROOT,env=environment,stdout=log,
                               stderr=subprocess.STDOUT,check=True)

if __name__=="__main__":
    main()
