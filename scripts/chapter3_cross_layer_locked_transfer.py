"""Evaluate the archived L8/L10/L12 A with frozen locked B and C on Pitts-val."""

import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_adaptive_impostors_public as evaluator
from scripts import chapter3_c_query_region_public as public
from scripts.train_slgd import parameter_hash, read, sha, write


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    s, region = public.s, public.region
    if os.environ.get('CUDA_VISIBLE_DEVICES') != s.budget.GPU:
        raise RuntimeError('CUDA must use the experiment GPU UUID')
    if torch.cuda.mem_get_info()[0] < 2200 * 1024**2:
        raise RuntimeError('The compact run needs 2200 MiB free GPU memory')
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cross = Path('logs/conditional_complement_v1/train_c_cross_condition/last.pt')
    locked = Path('logs/chapter3_abc_locked_322_v1/model/c_locked.pt')
    output = Path('logs/chapter3_cross_layer_locked_transfer_v1')
    output.mkdir(exist_ok=True)
    _, tag, base, q, g, truth, archived, *_ = benchmark = next(evaluator.benchmark(False, False))
    dataset = benchmark[0]
    _, baseline = evaluator.compact_evaluate(base[g], base[q], truth)
    np.testing.assert_array_equal(baseline, archived)
    print(tag, 'reproduced locked L12 A+B:', baseline.sum(0).tolist(), flush=True)

    model = s.intervention.build(s.rules.settings(True), torch.device('cuda')).eval()
    model.neck.arm = 'c_cross_condition'
    model.fusion_layers = (8, 10, 12)
    checkpoint = torch.load(cross, weights_only=True, map_location='cpu')
    parameters = dict(model.named_parameters())
    expected = {name for name in parameters if name.startswith('neck.') and not name.startswith('neck.aux.')}
    if set(checkpoint['parameters']) != expected:
        raise ValueError('Cross-layer parameter set differs from the live neck')
    for name in expected:
        parameters[name].requires_grad_(True)
    state = s.intervention.complement.load_parameters(model, cross)
    if (state['contract_sha256'] != sha(cross.parent / 'contract.json')
            or parameter_hash(model) != read(cross.parent / 'summary.json')['final_parameter_sha256']):
        raise ValueError('Cross-layer weights differ from the completed A run')
    model.requires_grad_(False)
    predictor = region.predictor.load_head().cuda().eval()
    agg = model.visual.aggregator
    weights = torch.load(locked, weights_only=True, map_location='cpu')
    heads = {}
    for seed in (42, 43, 44):
        key = f'online_{seed}'
        head = public.c.SharedRouter(agg.proj_c.in_channels, agg.boqs).cuda().eval()
        head.load_state_dict(weights[key])
        heads[key] = head

    descriptors = {name: np.empty_like(base) for name in ('cross_a', 'cross_ab', *heads)}
    first_batch_checks = {}
    for step, (images, ids) in enumerate(DataLoader(dataset, batch_size=2, num_workers=4)):
        layers = region.selected_features(model, images.cuda())
        last = layers[-1]
        a, _, raw = model.neck(layers)
        prediction = predictor(region.predictor.regional_features(last)).squeeze(-1)
        weights = region.predictor.multipliers(last[:, :1], raw.norm(dim=1, keepdim=True).cpu(),
                                               prediction.cpu(), ids.tolist())[1]
        delta = s.budget.allocate(last * (1 - 4e-6), raw, weights.cuda())
        ab = (last + delta).contiguous()
        values = public.read_many(agg, ab, heads)
        values['cross_a'] = model.readout(a.contiguous())
        values['cross_ab'] = model.readout(ab)
        if step == 0:
            repeated = model.neck((last, last, last))[2]
            first_batch_checks = dict(
                l8_l12_max_diff=float((layers[0] - last).abs().max()),
                l10_l12_max_diff=float((layers[1] - last).abs().max()),
                real_repeated_residual_max_diff=float((raw - repeated).abs().max()),
                residual_budget_relative_error=float(
                    (delta.flatten(1).norm(dim=1) / (.8 * raw.flatten(1).norm(dim=1)) - 1).abs().max()),
                residual_patch_cap_excess=float((delta.norm(dim=1) - .025 * last.norm(dim=1)).max()),
                descriptor_unit_norm_max_error=max(float((x.norm(dim=1) - 1).abs().max()) for x in values.values()),
            )
            assert min(list(first_batch_checks.values())[:3]) > 1e-6
            assert first_batch_checks['residual_budget_relative_error'] < 1e-4
            assert first_batch_checks['residual_patch_cap_excess'] <= 1e-6
            assert first_batch_checks['descriptor_unit_norm_max_error'] < 1e-5
            write(output / 'integration_checks.json', first_batch_checks)
            print('Verified end-to-end:', first_batch_checks, flush=True)
        rows = ids.numpy()
        for name, value in values.items():
            descriptors[name][rows] = value.cpu().numpy()
        if (step + 1) % 1000 == 0:
            print(tag, int(ids[-1]) + 1, '/', len(dataset), flush=True)

    hits = {'locked_l12_ab': baseline}
    for name, bank in descriptors.items():
        _, hits[name] = evaluator.compact_evaluate(bank[g], bank[q], truth)
    summary = {
        name: dict(correct=rows.sum(0).tolist(), gained=(rows & ~baseline).sum(0).tolist(),
                   lost=(~rows & baseline).sum(0).tolist()) for name, rows in hits.items()
    }
    np.savez_compressed(output / 'hits.npz', **hits)
    write(output / 'summary.json', dict(dataset=tag, measures=['R@1', 'R@10'], num_queries=len(q),
          num_references=len(g), cross_a_sha256=sha(cross), locked_c_sha256=sha(locked),
          first_batch_checks=first_batch_checks, results=summary))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
