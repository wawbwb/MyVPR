"""Measure held-out correspondence in the fitted overlap readouts."""

import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import chapter3_overlap_readout as study


def correspondence(packed, head, vertical):
    size = study.EDGE**2 * head.width
    local = head.norm(packed[:, :size].reshape(len(packed), study.EDGE**2, head.width))
    logits = head.pool(local)
    slots = logits.transpose(1, 2).softmax(dim=-1) @ local
    routing = (local @ slots.transpose(1, 2) / head.width**.5).softmax(dim=-1)
    for scores in (logits.softmax(dim=-1), routing):
        left, right = study.overlap_regions(*scores.chunk(2), vertical=vertical)
        true_error = (left - right).square().sum(dim=-1).mean(dim=-1)
        average_shuffled_error = (
            left.square().sum(dim=-1).mean(dim=-1)
            + right.square().sum(dim=-1).mean(dim=-1)
            - 2 * (left.mean(dim=1) * right.mean(dim=1)).sum(dim=-1)
        )
        yield true_error, average_shuffled_error


def estimate(values, resamples):
    return dict(mean=float(values.mean()),
                interval=np.quantile(values[resamples].mean(axis=1), [.025, .975]).tolist())


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    args = study.rules.settings(True)
    data, _, source = study.rules.context(args)
    plan = source['config']['plan']
    rng = np.random.default_rng(119)
    places = sorted(rng.choice(len(plan['query_places']), 64, replace=False).tolist())
    batches = DataLoader(Subset(study.readout.PlannedPlaces(data, plan), places),
                         batch_size=4, num_workers=args.workers, collate_fn=study.readout.collate)
    model = study.intervention.build(args, 'cpu')
    projection = study.make_projection(model, 'cpu')
    heads = study.build_heads(model.visual.aggregator, 'cpu')
    checkpoint = study.OUT/'readout.pt'
    digest = study.sha(checkpoint)
    if digest != study.read(study.OUT/'training_summary.json')['checkpoint_sha256']:
        raise ValueError('Fitted readout checkpoint differs')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for arm, head in heads.items():
        head.load_state_dict(weights[arm])
        head.eval()

    measurements = {arm: [] for arm in study.ARMS[1:]}
    for batch, (images, indices, _) in enumerate(batches):
        expected = [4 * place + view for place in places[4*batch:4*(batch+1)] for view in range(4)]
        if indices.tolist() != expected:
            raise ValueError('Held-out image order changed')
        base, packed = study.frozen(model, projection, images, 'cpu')
        by_arm = {arm: [] for arm in heads}
        for vertical in (False, True):
            crops = study.crop_pair(images, int(vertical))
            _, cropped = study.frozen(model, projection, torch.cat(crops), 'cpu')
            for arm, head in heads.items():
                by_arm[arm].append(torch.stack([score for pair in correspondence(cropped, head, vertical)
                                                for score in pair], dim=-1))
        for arm, head in heads.items():
            predicted, _ = head(base, packed)
            delta = (predicted - base).norm(dim=-1)
            values = torch.stack(by_arm[arm]).mean(dim=0)
            measurements[arm].append(torch.cat((values, delta[:, None]), dim=-1)
                                     .reshape(-1, 4, 5).mean(dim=1).numpy())
        if (batch + 1) % 4 == 0:
            print(f'Held-out places {(batch + 1)*4}/{len(places)}', flush=True)

    averages = {arm: np.concatenate(parts).astype(np.float64) for arm, parts in measurements.items()}
    names = ('slot_true', 'slot_shuffled', 'routing_true', 'routing_shuffled', 'descriptor_delta_l2')
    resamples = rng.integers(0, len(places), size=(2000, len(places)))
    summary = {arm: {name: estimate(values[:, i], resamples) for i, name in enumerate(names)}
               for arm, values in averages.items()}
    differences = {}
    for arm in ('crop_only', 'shuffled'):
        difference = averages['aligned'] - averages[arm]
        differences[arm] = {
            name: estimate(difference[:, i+1] - difference[:, i], resamples)
            for i, name in ((0, 'slot_shuffled_minus_true'), (2, 'routing_shuffled_minus_true'))
        }
    output = study.OUT.with_name('chapter3_overlap_validation_v1')
    output.mkdir(exist_ok=True)
    study.write(output/'summary.json', dict(training_checkpoint=digest, source_places=places,
                images=len(places)*4, axes=['horizontal', 'vertical'], grouped_bootstrap=2000,
                metrics=summary, aligned_minus=differences))
    print(output/'summary.json', flush=True)


if __name__ == '__main__':
    main()
