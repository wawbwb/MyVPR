"""Wait for GPU space, then run the registered experiment."""
import sys,os,time,subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"logs/chapter3_clean_joint_v2"
GPU="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.chdir(ROOT)
while True:
    output=subprocess.check_output(["nvidia-smi","-i",GPU,"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    free=int(output.strip())
    if free>=14000:
        break
    (OUT/"status.json").write_text(json.dumps(dict(phase="waiting_gpu",free_gpu_MiB=free,required_MiB=14000)),encoding="utf8")
    print("Waiting GPU free",free,"MiB",flush=True)
    time.sleep(30)
print("Starting registered pipeline",flush=True)
result=subprocess.run([sys.executable,"-Bu","scripts/run_clean_joint_v2.py"])
raise SystemExit(result.returncode)
