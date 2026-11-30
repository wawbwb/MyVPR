"""Refine the 280 A/B budget around the first sweep's low-residual region."""
import fcntl
import os
import sys
from pathlib import Path

import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from scripts import chapter3_ab_280_sweep_20261123 as sweep

OUT = ROOT/'logs/chapter3_ab_280_refine_20261123'
FIRST = sweep.OUT
GRID = (
    (.15, .50, 4), (.15, .75, 2),
    (.20, .50, 4), (.20, .75, 4),
    (.20, .50, 2), (.20, .75, 2),
    (.30, .00, 4), (.30, .50, 4), (.30, .75, 4),
)


def run_dataset(model, head, dataset, candidates):
    sweep.CANDIDATES = candidates
    tag = f'{dataset.dataset_name}_280'
    report = OUT/f'{tag}.json'
    if report.exists():
        return sweep.read(report)
    return sweep.evaluate(model, head, dataset)


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != sweep.prior.pilot.GPU:
        raise ValueError('Expected the project GPU UUID')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        first = sweep.read(FIRST/'summary.json')
        if first['dual_gain']:
            raise ValueError('Refinement is intended for a sweep with no dual gain')
        if torch.cuda.mem_get_info()[0] < 5*1024**3:
            raise RuntimeError('Insufficient GPU headroom')
        memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(4*1024**3 / memory)
        datasets = sweep.benchmark_datasets(280)
        old = first['contract']
        if sweep.sha(sweep.A_SOURCE/'last.pt') != old['a'] or sweep.sha(sweep.B_SOURCE/'head.pt') != old['b']:
            raise ValueError('Frozen A/B checkpoints differ')
        dataset_hashes = {ds.dataset_name:sweep.prior.predictor.retrieval.metadata(ds) for ds in datasets}
        if dataset_hashes != old['benchmark']:
            raise ValueError('Differing benchmark populations')
        contract = dict(first_summary=sweep.sha(FIRST/'summary.json'), grids=[list(c) for c in GRID],
            selection='Transfer all MSLS R@1 gains to Pitts30k-val at the same settings',
            launcher_sha256=sweep.sha(Path(__file__)), first_script_sha256=sweep.sha(Path(sweep.__file__)),
            dataset=dataset_hashes, a=old['a'], b=old['b'], resolution=280)
        sweep.OUT = OUT
        sweep.CANDIDATES = GRID
        sweep.open_contract(OUT, contract, True)
        model = sweep.build(sweep.settings(True), torch.device('cuda'))
        head = sweep.prior.predictor.load_head().cuda()
        sweep.probe(model, head, datasets)
        msls, pitts = datasets
        msls_result = run_dataset(model, head, msls, GRID)
        winners = [cfg for cfg in GRID if msls_result['results'][sweep.name(cfg)]['vs_official']['net'] > 0]
        # Matched uniform controls distinguish B from a smaller A budget.
        transfer = tuple(dict.fromkeys([*winners, *((a, 0., 4) for a, _, _ in winners)]))
        reports = {'msls-val_280':msls_result}
        dual_gain = []
        if transfer:
            pitts_result = run_dataset(model, head, pitts, transfer)
            reports['pitts30k-val_280'] = pitts_result
            dual_gain = [sweep.name(cfg) for cfg in winners
                         if pitts_result['results'][sweep.name(cfg)]['vs_official']['net'] > 0]
        sweep.write(OUT/'summary.json',dict(contract=contract,reports=reports,
             msls_winners=[sweep.name(c) for c in winners],dual_gain=dual_gain))
        sweep.write(OUT/'progress.json',dict(phase='complete',dual_gain=dual_gain))
        print('COMPLETE', dual_gain, flush=True)


if __name__ == '__main__':
    main()
