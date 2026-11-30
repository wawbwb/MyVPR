"""A emits a raw residual. Compare global and patch-level limits entirely inside B."""

import fcntl
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_b_independent_clamp as prior
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import code_hash, read, sha, write
from src.models.conv_residual_ablation import residual_from_raw

OUT = Path('logs/chapter3_b_all_clamps_v1')
CAPS = (.020, .025, .035, .050)
ARMS = ('relocated_ab', 'global_uniform', 'global_predicted', 'cap020_predicted',
        'cap025_uniform', 'cap025_predicted', 'cap035_predicted', 'cap050_predicted',
        'cap025_rms_predicted', 'cap025_rms_native')


def regional_weights(last, residual, predictor, ids):
    region = prior.public.region
    scores = predictor(region.predictor.regional_features(last)).squeeze(-1)
    proposal = residual.norm(dim=1, keepdim=True).cpu()
    return region.predictor.multipliers(last[:, :1], proposal, scores.cpu(), ids.tolist())[1].cuda()


def allocate_all(last, raw, bounded, predictor, ids, tau):
    s = prior.public.s
    original_weights = regional_weights(last, bounded, predictor, ids)
    original = s.budget.allocate(last * (1 - 4e-6), bounded, original_weights)
    prediction = regional_weights(last, raw, predictor, ids)
    # B optionally performs per-patch scale adaptation before allocating lengths.
    rms = last.square().mean(dim=1, keepdim=True).sqrt()
    normalized = prior.CAP * rms * raw
    native_prediction = regional_weights(last, normalized, predictor, ids)
    uniform = torch.ones_like(prediction)
    request = tau * prior.norm(last)
    feature_lengths = last.norm(dim=1)

    global_proposals = (raw, raw * prediction[:, None])
    globally_bounded = tuple(proposal * (request / prior.norm(proposal).clamp_min(1e-12))[:, None, None, None]
                             for proposal in global_proposals)
    limits = (CAPS[0], CAPS[1], CAPS[1], CAPS[2], CAPS[3], CAPS[1], CAPS[1])
    caps = torch.stack([p * feature_lengths for p in limits]).flatten(0, 1)
    inputs = torch.stack((raw, raw, raw, raw, raw, normalized, normalized)).flatten(0, 1)
    weights = torch.stack((prediction, uniform, prediction, prediction, prediction,
                           prediction, native_prediction)).flatten(0, 1)
    deltas, effective = prior.allocate(inputs, weights, caps, request.repeat(len(limits)))
    controlled = (original, *globally_bounded, *deltas.split(len(last)))
    expected = torch.cat((request, request, effective)).reshape(-1, len(last))
    patch_rate = torch.stack([value.norm(dim=1) / feature_lengths.clamp_min(1e-12)
                              for value in controlled]).flatten(2)
    lengths = torch.stack([prior.norm(value) for value in controlled])
    return controlled, expected, patch_rate, lengths


def evaluate(model, predictor, choice, tau):
    data, tag, archived, q, g, truth, archived_hits, *_ = next(prior.evaluation.benchmark(*prior.DATASETS[choice]))
    path = OUT / f'{tag}.json'
    if path.exists():
        return
    tracked = {arm: np.empty_like(archived) for arm in ARMS}
    worst_patch = torch.zeros(len(ARMS), device='cuda')
    patch_over_025 = torch.zeros(len(ARMS), device='cuda', dtype=torch.int64)
    patch_count = 0
    nominal = torch.tensor((.025, float('inf'), float('inf'), .020, .025, .025,
                            .035, .050, .025, .025), device='cuda')[:, None, None]
    biggest_limit_error = torch.zeros((), device='cuda')
    biggest_budget_error = torch.zeros((), device='cuda')
    forward = prior.public.region.selected_features
    for step, (images, ids) in enumerate(DataLoader(data, batch_size=2, num_workers=4), 1):
        layers = forward(model, images.cuda())
        last = layers[-1]
        _, _, former_bound = model.neck(layers)
        raw = model.neck.last_raw
        # This path relocates the original A RMS/tanh into B without changing rounding.
        relocated = model.neck.output_scale * residual_from_raw(last, raw, 'rms_tanh')
        if step == 1:
            torch.testing.assert_close(relocated, former_bound, rtol=0, atol=0)
        deltas, expected, ratios, lengths = allocate_all(last, raw, relocated, predictor, ids, tau)
        biggest_budget_error = torch.maximum(biggest_budget_error,
                    ((lengths[1:] - expected).abs() / expected.clamp_min(1e-12)).max())
        biggest_limit_error = torch.maximum(biggest_limit_error, (ratios - nominal).max())
        worst_patch = torch.maximum(worst_patch, ratios.flatten(1).amax(1))
        patch_over_025 += (ratios > .0251).flatten(1).sum(1)
        patch_count += ratios.shape[1] * ratios.shape[2]
        for arm, delta in zip(ARMS, deltas):
            tracked[arm][ids.numpy()] = model.readout((last + delta).contiguous()).cpu().numpy()
        if step == 1 or step % 1000 == 0:
            np.testing.assert_allclose(tracked['relocated_ab'][ids.numpy()], archived[ids.numpy()], rtol=.001, atol=3e-5)
            print(tag, 'encoded', int(ids[-1])+1, '/', len(data), flush=True)

    checked = dict(max_budget_relative_error=float(biggest_budget_error),
                   max_patch_limit_excess=float(biggest_limit_error))
    if checked['max_budget_relative_error'] > 1e-4 or checked['max_patch_limit_excess'] > 1e-5:
        raise ValueError(f'B limit or budget was violated: {checked}')
    hits = {k: prior.evaluation.compact_evaluate(v[g], v[q], truth)[1] for k, v in tracked.items()}
    np.testing.assert_array_equal(hits['relocated_ab'], archived_hits)
    pairs = {'global_predicted': 'global_uniform', 'cap025_uniform': 'global_uniform',
             'cap025_predicted': 'cap025_uniform', 'cap020_predicted': 'global_predicted',
             'cap035_predicted': 'global_predicted', 'cap050_predicted': 'global_predicted',
             'cap025_rms_predicted': 'cap025_predicted', 'cap025_rms_native': 'cap025_rms_predicted'}
    np.savez_compressed(OUT / f'{tag}_hits.npz', **hits)
    report = dict(dataset=tag, queries=len(q), references=len(g), budget_ratio=tau, checks=checked,
                  vs_archived={k: prior.scores(v, archived_hits) for k, v in hits.items()},
                  comparisons={k: dict(reference=ref, **prior.scores(hits[k], hits[ref])) for k, ref in pairs.items()},
                  max_patch_ratio=dict(zip(ARMS, worst_patch.tolist())),
                  fraction_over_archived_cap=dict(zip(ARMS, (patch_over_025 / patch_count).tolist())))
    write(path, report)
    print(tag, {name: value['correct'] for name, value in report['vs_archived'].items()}, flush=True)


@torch.inference_mode()
def main(choices):
    os.chdir(ROOT)
    s, region = prior.public.s, prior.public.region
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU or torch.cuda.mem_get_info()[0] < 2200 * 1024**2:
        raise RuntimeError('Expected 2200 MiB free on the experiment GPU')
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = prior.OUT / 'calibration.json'
    tau = read(source)['ratio']
    paths = (source, prior.OUT/'contract.json', s.budget.ARM/'last.pt', region.predictor.OUT/'head.pt')
    lock_path = OUT.parent / f'{OUT.name}.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        open_contract(OUT, dict(code=code_hash(Path(__file__)), allocator=code_hash(Path(prior.__file__)),
                                files={str(p): sha(p) for p in paths}, budget=tau,
                                arms=list(ARMS), caps=list(CAPS)), resume=True)
        model = s.intervention.build(s.rules.settings(True), torch.device('cuda'))
        predictor = region.predictor.load_head().cuda().eval()
        for choice in choices:
            evaluate(model, predictor, choice, tau)


if __name__ == '__main__':
    main(sys.argv[1:] or list(prior.DATASETS))
