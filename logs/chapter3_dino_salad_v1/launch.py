"""Run the isolated DINO SALAD experiment after queue prerequisites."""
import os,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]));sys.path.insert(0,str(OUT))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from queue_launch import predecessor_complete
ready,reason=predecessor_complete()
if not ready:raise RuntimeError('SALAD must wait for all predecessor arms and evaluations: '+reason)
import experiment
experiment.main()
