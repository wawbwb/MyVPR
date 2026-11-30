"""Fail-closed smoke, pilot, formal pipeline with frozen source manifest."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import fcntl
import time
import traceback
from scripts.train_clean_joint import execute,OUT,SOURCES
from scripts.train_light_abc_vpr import read,write,sha,GPU
from scripts.clean_joint_eval import report
from scripts.audit_clean_joint import audit


def main():
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    contract=dict(sources={n:sha(ROOT/n) for n in SOURCES},steps=1536,seed_pilot=42,
        mining=dict(training_places=4096,views=4,interval=256,anchors=8,rivals=8,
                    weights="softmax(-clip(margin,-.2,.5)/.05)",rival_conflicts="ranked fallback"),
        error_set="union of frozen BoQ and independently trained AB R@1 failures; reference AB",
        safety="reference positive margin drops >.008; both grids; zero crossings also reported",
        source_policy="fresh random adapters, frozen official, historical logs read-only",
        A="128dim two conv anchor stages without SASF, nonzero internal out, zero final up",
        B="rho=.025,tanh raw,softmax(tanh score)*36,exact image energy",
        C="4x4 context transformer, unmodified q_base, bias only,STE=.10",
        loss="MS(alpha1,beta50,base0)+.15 KL(tau.07);ABC equal branch weights",
        optimizer=dict(rates=[.00025,.0005,.0004],wd=.001,warmup=.05,end=.2,clip=1,ema=.995))
    if (OUT/"contract.json").exists():assert read(OUT/"contract.json")==contract
    else:write(OUT/"contract.json",contract)
    for n in SOURCES:
        dest=OUT/"source"/n;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert sha(dest)==sha(ROOT/n)
        else:dest.write_bytes((ROOT/n).read_bytes())
    def status(name):
        write(OUT/"status.json",dict(phase=name));report(OUT)
    with (OUT/"pipeline.lock").open("a") as pipeline,Path("/tmp/chapter3_"+GPU+".lock").open("a") as gpu:
        fcntl.flock(pipeline,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            status("history_baseline")
            while not (OUT/"audit/before.json").exists():time.sleep(30)
            for phase in ("smoke","pilot","formal"):
                if phase=="formal" and not read(OUT/"pilot/gate.json")["passed"]:
                    status("stopped_pilot_gate");return
                status(phase)
                if not (OUT/phase/"complete.json").exists():execute(phase)
                status("audit_after_"+phase);audit("after_"+phase)
            status("complete")
        except Exception as exc:
            write(OUT/"failure.json",dict(error=str(exc),traceback=traceback.format_exc()))
            status("failed")
            raise


if __name__=="__main__":main()
