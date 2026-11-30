"""Reproduce one fixed joint-training configuration without parameter screening."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_joint_cumulative as study
from scripts.slgd_mid_screen import dataset, open_contract
from scripts.train_hcen_vpr import tensor_hash
from scripts.train_slgd import code_hash, read, sha, write
from src.models.official_boq import WEIGHT_SHA, load_official

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', required=True, type=Path)
    parser.add_argument('--variant', choices=('a', 'ab', 'abc'), default='abc')
    args = parser.parse_args()
    recipe_path = args.recipe.resolve(strict=True)
    recipe = read(recipe_path)
    os.chdir(ROOT)
    protocol = study.p
    s = protocol.public.s
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 2200*1024**2:
        raise RuntimeError('Need 2200 MiB free on the expected GPU')
    torch.cuda.set_per_process_memory_fraction(.07)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    config = s.rules.settings(True)
    data = dataset(config)
    lookup = {str(place): i for i, place in enumerate(data.places_ids)}
    settings, tau, fit_rows = recipe['settings'], recipe['tau'], recipe['fit']
    if settings not in study.ARMS or not 0 < tau <= study.first.PATCH_CAP:
        raise ValueError('Unknown recipe settings or invalid residual budget')
    index = [lookup[name] for name in recipe['gsv_place_ids']]
    if len(set(index)) != study.POOL or len(index) != study.POOL or len(fit_rows) != study.TOTAL_STEPS:
        raise ValueError('Unexpected training recipe dimensions')
    if any(len(row) != len(set(row)) or len(row) != 8 or min(row) < 0 or max(row) >= len(index)
           for row in fit_rows):
        raise ValueError('Invalid place index or repeated place in a training batch')
    output = Path(f'logs/chapter3_joint_v3_single_{args.variant}_{settings}_seed{study.SEED}')
    study.OUT = output
    with output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        open_contract(output, dict(code=code_hash(Path(__file__)), study=code_hash(Path(study.__file__)),
                                  settings=settings, variant=args.variant, recipe=sha(recipe_path), tau=tau,
                                  steps=study.TOTAL_STEPS, seed=study.SEED,
                                  published_checkpoint=WEIGHT_SHA), resume=True)
        visual = load_official(config.official_cache, config.dino_source, 'cuda')
        model = s.intervention.complement.make_adapter(visual, .025)
        model.eval().requires_grad_(False)
        model.fusion_layers = (8, 10, 12)
        digest = tensor_hash(model.visual)
        init = study.initial_arm(model, tau)
        bank = study.feature_bank(model, data, index, list(range(study.POOL)))
        trials = {args.variant: study.build(init, settings, args.variant)}
        traces = study.fit(model, trials, bank, fit_rows, study.TOTAL_STEPS, output/'training.pt')
        assert tensor_hash(model.visual) == digest
        write(output/'train.json', dict(steps=study.TOTAL_STEPS, trace=traces))


if __name__ == '__main__':
    main()
