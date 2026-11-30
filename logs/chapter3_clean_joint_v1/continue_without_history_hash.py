"""User-authorized continuation without full historical SHA256 scans."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import fcntl
import traceback
from datetime import datetime,timezone
from scripts.train_clean_joint import execute,OUT,SOURCES
from scripts.train_light_abc_vpr import read,write,sha,GPU
from scripts.clean_joint_eval import report

def main():
    os.chdir(ROOT)
    original=read(OUT/"contract.json")
    assert original["sources"]=={n:sha(ROOT/n) for n in SOURCES}
    write(OUT/"audit/user_override.json",dict(
        requested="不要校验了，直接开始",
        timestamp=datetime.now(timezone.utc).isoformat(),
        full_history_content_audit="skipped by user instruction",
        original_contract_sha256=sha(OUT/"contract.json"),
        prior_partial_progress="audit/before.log",
        checks_retained=["frozen official tensor identity","historical metadata","source manifest"]))
    def status(phase):
        write(OUT/"status.json",dict(phase=phase,full_history_content_audit="skipped_user_instruction"))
        report(OUT)
    with (OUT/"pipeline.lock").open("a") as p,Path("/tmp/chapter3_"+GPU+".lock").open("a") as g:
        fcntl.flock(p,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for phase in ("smoke","pilot","formal"):
                if phase=="formal" and not read(OUT/"pilot/gate.json")["passed"]:
                    status("stopped_pilot_gate")
                    return
                status(phase)
                if not (OUT/phase/"complete.json").exists():
                    execute(phase)
            status("complete")
        except Exception as e:
            write(OUT/"failure.json",dict(error=str(e),traceback=traceback.format_exc()))
            status("failed")
            raise
if __name__=="__main__":main()