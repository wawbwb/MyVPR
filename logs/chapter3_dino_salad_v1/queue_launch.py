"""Metadata-only server queue: no torch import/GPU until predecessor completes."""
import os,sys,json,time,fcntl
from pathlib import Path
from datetime import datetime

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PREDECESSOR=ROOT/'logs/chapter3_dino_sgem_ft2_v1'
EXPECTED=('arm_base','arm_a','arm_ab','arm_abc_struct','arm_abc_full')
DATA={'pitts-val':7608,'pitts-test':6816,'msls-val':740}
GPU_LOCK='/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock'

def read(path):return json.loads(path.read_text())

def predecessor_complete(root=PREDECESSOR):
    try:
        s=read(root/'status.json')
        if s.get('phase')!='complete':return False,'predecessor_'+str(s.get('phase','unknown'))
        scope=read(root/'scope_completion.json')
        if set(scope.get('completed',[]))!=set(EXPECTED) or scope.get('skipped'):return False,'predecessor_incomplete_scope'
        if not (root/'final_report.md').is_file():return False,'predecessor_report_missing'
        for arm in EXPECTED:
            if read(root/arm/'complete.json').get('steps')!=2000:return False,'predecessor_training_incomplete_'+arm
            if not (root/arm/'final.pt').is_file():return False,'predecessor_checkpoint_missing_'+arm
            for ds,n in DATA.items():
                p=root/arm/(ds+'_322.json');r=read(p)
                if r.get('queries')!=n or r.get('dimension')!=768 or len(r.get('counts',[]))<3:return False,'predecessor_eval_incomplete_'+arm+'_'+ds
                if not p.with_suffix('.npz').is_file():return False,'predecessor_query_results_missing_'+arm+'_'+ds
        return True,'all_five_arms_and_15_public_evaluations_complete'
    except (OSError,ValueError,KeyError):return False,'predecessor_completion_files_pending'

def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def main():
    OUT.mkdir(exist_ok=True)
    guard=open(OUT/'queue.lock','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=None
    while True:
        ready,reason=predecessor_complete()
        now=datetime.now().astimezone().isoformat()
        entry=dict(phase='queued',reason=reason,predecessor=str(PREDECESSOR),pid=os.getpid(),updated=now,
            hashes=False,GPU_allocated=False)
        write(OUT/'queue_status.json',entry);write(OUT/'status.json',entry)
        if reason!=previous:print(now,reason,flush=True);previous=reason
        if ready:
            lock=open(GPU_LOCK,'a')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();time.sleep(30);continue
            # Hold the same kernel lock through exec: no launch race and no
            # need to release/reacquire between the queue and experiment.
            os.set_inheritable(lock.fileno(),True)
            env=os.environ.copy();env['CHAPTER3_GPU_LOCK_FD']=str(lock.fileno());env['PYTHONDONTWRITEBYTECODE']='1'
            write(OUT/'queue_status.json',dict(phase='launched',pid=os.getpid(),launched=now,predecessor=str(PREDECESSOR),completion_verified=True))
            write(OUT/'pid.json',dict(pid=os.getpid()))
            print(now,'prerequisite complete; GPU mutex acquired; launching SALAD',flush=True)
            os.chdir(ROOT)
            os.execve(sys.executable,[sys.executable,'-Bu',str(OUT/'launch.py')],env)
        time.sleep(30)

if __name__=='__main__':main()
