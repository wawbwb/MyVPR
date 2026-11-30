"""Synthetic-only test of the actual 4224-gallery,1536-episode evaluation code."""
import os
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import fcntl
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_light_abc_v3 import all_galleries, summaries, OUT, GPU, write


def main():
    os.chdir(ROOT); torch.set_num_threads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU and torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0] > 4000*1024**2
    with Path('/tmp/chapter3_'+GPU+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        values = np.zeros((16896, 12288), np.float32)
        labels = np.repeat(np.arange(4224), 4)
        values[np.arange(16896), labels] = 1.
        gps = np.stack((30+labels*.001, np.full(16896, 100.)), axis=1)
        raw = all_galleries(values, gps)
        assert raw['hits'][:, 0].sum() == 1536
        assert (raw['margin'] == 1).all()
        assert np.array_equal(raw['top20'][:, 0], raw['query_ids']//4)
        ids, count = np.unique(raw['query_ids'], return_counts=True)
        assert len(ids) == 512 and (count == 3).all()
        assert np.array_equal(np.bincount(raw['gallery_views']), np.full(4, 384))
        summary = summaries(raw, raw, raw)
        assert summary['r1'] == 1536 and summary['gview0']['r1'] == 384
        assert summary['boundary256_margin'] == 1 and summary['worst10_margin'] == 1
        damaged = {k: v.copy() for k, v in raw.items()}
        damaged['margin'][[0, 384, 768]] -= .009
        changed = summaries(damaged, raw, raw)
        assert changed['safety_vs_a']['damaged'] == 3
        assert changed['safety_vs_a']['rate'] == 3/1536
        tail = {k: v.copy() for k, v in raw.items()}
        tail['margin'][1000] = .5
        tails = summaries(tail, raw, raw)
        assert tails['worst10_margin'] == 1. and tails['candidate_worst10_margin'] < 1.
        write(OUT/'gsv_protocol_unit.json', dict(passed=True, synthetic_only=True, public_access=False,
              matched1536_episodes=True, unique512_queries=True, perview384=True,
              positive_gallery_index_correct=True, safety_drop_denominator_correct=True))
        print('SYNTHETIC FOUR-GALLERY EVALUATION PASSED', flush=True)


if __name__ == '__main__': main()
