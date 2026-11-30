"""Repeat the frozen A1+B metric study with a less aggressive projection."""

from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import chapter3_c_metric_projection as study

if __name__=='__main__':
    study.DIM=4096
    study.OUT=Path('logs/chapter3_c_metric_projection_4096_v1')
    study.main()
