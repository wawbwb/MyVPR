"""Start/resume the isolated v3 experiment."""
import os,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(OUT));sys.path.insert(0,str(ROOT))
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
# A historical CPU-only directory named checks must never shadow local checks.
sys.path.remove(str(OUT));sys.path.insert(0,str(OUT))
import experiment
experiment.main()
