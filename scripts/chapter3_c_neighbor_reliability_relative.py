"""Use reference-library-relative graph statistics and test the gate definition."""

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import chapter3_c_neighbor_reliability as study

raw_features=study.edge_features


def relative_features(ids,scores):
    values,mutual=raw_features(ids,scores)
    scale=max(float(scores.std()),1e-5)
    values[:,:,0]=(scores-scores.mean())/scale
    values[:,:,1]/=scale
    density=scores.mean(axis=1)
    values[:,:,5]=(density[ids]-density[:,None])/scale
    overlap=values[:,:,7].copy()
    values[:,:,7]=(overlap-overlap.mean())/max(float(overlap.std()),1e-5)
    return values,mutual


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate',choices=('retained','conditional'),default='retained')
    args=parser.parse_args()
    study.edge_features=relative_features
    study.FEATURES=('relative_cosine','relative_gap','rank','reciprocal','reverse_rank',
                    'relative_neighbor_density','neighbor_reciprocal_degree','relative_overlap')
    study.GATE_MODE='retained_mass' if args.gate=='retained' else 'conditional_confidence'
    study.OUT=Path('logs/chapter3_c_neighbor_relative_v2' if args.gate=='retained'
                   else 'logs/chapter3_c_neighbor_relative_conditional_v3')
    study.ENTRY_FILE=Path(__file__)
    study.main()
