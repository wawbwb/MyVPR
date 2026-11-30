"""Run/resume exactly two frozen-DINO CAR-SALAD verification arms."""
import os,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]));sys.path.insert(0,str(OUT))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import experiment
experiment.main()
