"""Train matched BoQ Value readouts with and without an explicit hard rank loss."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts import chapter3_overlap_readout as shared
from src.chapter3_hard_rank import MIN_METRES, RANK_WEIGHT, TEMPERATURE, mine, ranking_loss

OUT = Path('logs/chapter3_c_rank_readout_v1')
ARMS = ('boq', 'retrieval', 'hard_rank')
BATCHES = 128
STEPS = 512
NEAR_MARGIN = .02
VALUE_CAP = .10
EVAL_ALLOCATOR_MIB = 2048
EVAL_HEADROOM_MIB = 512
FITTED_TRAINING_CODE = '869b9e514373609b73449be64ed835c49ffc185ef89494565b168fe48106a1df'


def heads_for(model, device):
    original = shared.build_heads(model.visual.aggregator, device)
    heads = dict(retrieval=original['crop_only'], hard_rank=original['aligned'])
    for head in heads.values():
        head.rho = VALUE_CAP
    return heads


def targets_for(paths, schedule):
    target_path = OUT/'targets.pt'
    marker = OUT/'targets.json'
    if marker.is_file():
        if shared.sha(target_path) != shared.read(marker)['sha256']:
            raise ValueError('Frozen gallery targets changed')
        return torch.load(target_path, map_location='cpu', weights_only=True)

    by_place = {}
    for index, path in enumerate(paths):
        cache = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if cache['labels'].tolist() != np.repeat(schedule[index], 4).tolist():
            raise ValueError('The cache labels differ from the frozen GSV batch schedule')
        for offset, place in enumerate(schedule[index]):
            rows = slice(4*offset, 4*(offset+1))
            coord = cache['coords'][rows]
            if place in by_place:
                torch.testing.assert_close(coord, by_place[place][1], rtol=0, atol=0)
            else:
                by_place[place] = (cache['base'][rows].clone(), coord.clone())
    identities = {place: i for i, place in enumerate(by_place)}
    gallery = torch.cat([entry[0] for entry in by_place.values()])
    coordinates = torch.cat([entry[1] for entry in by_place.values()]).numpy()
    sample_rows = [torch.tensor([4*identities[place]+view for place in batch for view in range(4)])
                   for batch in schedule]
    positives, negatives, margins = [], [], []
    for q in np.array_split(np.arange(len(gallery)), np.arange(256, len(gallery), 256)):
        p, n, m = mine(gallery, coordinates, q)
        positives.append(p)
        negatives.append(n)
        margins.append(m)
    positive = torch.cat(positives)
    negative = torch.cat(negatives)
    margin = torch.cat(margins)
    eligible = int((margin <= NEAR_MARGIN).sum())
    if eligible == 0:
        raise ValueError('No train-only near-boundary queries found')
    targets = dict(gallery=gallery, rows=sample_rows, positive=positive, negative=negative, margin=margin)
    shared.readout.atomic_save(target_path, targets)
    shared.write(marker, dict(sha256=shared.sha(target_path), places=len(by_place),
                 rows=len(gallery), eligible=eligible, misranked=int((margin <= 0).sum()),
                 margin_quantiles=margin.quantile(torch.tensor([.1, .5, .9])).tolist()))
    return targets


def train(args, schedule):
    final = OUT/'readout.pt'
    if final.exists():
        if shared.sha(final) != shared.read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Fitted head checkpoint changed')
        return
    shared.write(OUT/'progress.json', dict(phase='verifying_cache'))
    paths = [shared.check_marker(shared.context.CACHE_SOURCE/'training_cache', i) for i in range(BATCHES)]
    shared.write(OUT/'progress.json', dict(phase='mining_training_gallery'))
    targets = targets_for(paths, schedule)
    print('TARGETS', shared.read(OUT/'targets.json'), flush=True)
    model = shared.intervention.build(args, 'cpu')
    heads = heads_for(model, 'cpu')
    lossfn = shared.VPRLossFunction()
    optimizers = {arm: torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.)
                  for arm, head in heads.items()}
    checkpoint = OUT/'checkpoint.pt'
    start, trace = 0, {arm: [] for arm in heads}
    contract_hash = shared.sha(OUT/'contract.json')
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['contract'] != contract_hash:
            raise ValueError('Training checkpoint identity differs')
        start, trace = state['step'], state['trace']
        for arm, head in heads.items():
            head.load_state_dict(state['models'][arm])
            optimizers[arm].load_state_dict(state['optimizers'][arm])

    gallery = targets['gallery']
    for step in range(start, STEPS):
        i = step % BATCHES
        batch = torch.load(paths[i], map_location='cpu', weights_only=True)
        rows = targets['rows'][i]
        positive = gallery[targets['positive'][rows]]
        negative = gallery[targets['negative'][rows]]
        eligible = targets['margin'][rows] <= NEAR_MARGIN
        for arm, head in heads.items():
            opt = optimizers[arm]
            opt.zero_grad(set_to_none=True)
            descriptors, delta = head(batch['base'], batch['local'])
            if step == 0:
                torch.testing.assert_close(descriptors, batch['base'], rtol=1e-6, atol=1e-6)
                if bool(delta.any()):
                    raise ValueError('Readout does not start exactly at A1+B')
            ms = shared.gps_filtered_retrieval(lossfn, descriptors, batch['labels'], batch['coords'].numpy())
            rank, margin = ranking_loss(descriptors, positive, negative, eligible)
            loss = ms + RANK_WEIGHT * rank if arm == 'hard_rank' else ms
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite readout loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            trace[arm].append(dict(ms=float(ms.detach()), rank=float(rank.detach()),
                margin_sum=float(margin.detach()[eligible].sum()), eligible=int(eligible.sum()),
                wrong=int((margin.detach()[eligible] <= 0).sum()),
                displacement=float(delta.detach().norm(dim=1).mean())))
        if (step + 1) % 16 == 0:
            shared.readout.atomic_save(checkpoint, dict(contract=contract_hash, step=step+1, trace=trace,
                models={a: h.state_dict() for a,h in heads.items()},
                optimizers={a: o.state_dict() for a,o in optimizers.items()}))
            shared.write(OUT/'progress.json', dict(phase='training', steps=step+1, total=STEPS))
            print('TRAIN', step+1, STEPS, flush=True)
    tmp = final.with_suffix('.pt.tmp')
    torch.save({arm: head.state_dict() for arm,head in heads.items()}, tmp)
    shared.write(OUT/'training_summary.json', dict(steps=STEPS, trace=trace, checkpoint_sha256=shared.sha(tmp)))
    tmp.replace(final)
    shared.write(OUT/'progress.json', dict(phase='training_complete'))


def comparison(rows):
    return dict(counts={a: sum(row['outcomes']) for a,row in rows.items()},
                recall={a: row['recall'] for a,row in rows.items()},
                hard_rank_vs={a: shared.exact_paired(rows[a]['outcomes'], rows['hard_rank']['outcomes'])
                              for a in ('boq', 'retrieval')})


def evaluate(args, subset):
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = shared.budget.GPU
        free, temp = map(int, subprocess.check_output(['nvidia-smi', '-i', gpu,
            '--query-gpu=memory.free,temperature.gpu', '--format=csv,noheader,nounits'],
            text=True).strip().split(','))
        if free < EVAL_ALLOCATOR_MIB + EVAL_HEADROOM_MIB:
            print(f'GPU evaluation pending: free={free} MiB, temperature={temp} C', flush=True)
            return
        if os.environ.get('CUDA_VISIBLE_DEVICES') != gpu or torch.cuda.device_count() != 1:
            raise ValueError('Expected only the configured evaluation GPU')
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(EVAL_ALLOCATOR_MIB * 1024**2 / total_bytes, 0)
        print(f'EVAL GPU ready: {free} MiB free, {temp} C, '
              f'{EVAL_ALLOCATOR_MIB} MiB PyTorch allocator limit', flush=True)
        shared.write(OUT/'evaluation_launch.json', dict(code=shared.code_hash(Path(__file__)),
            gpu=gpu, temperature_c=temp, free_mib=free, allocator_limit_mib=EVAL_ALLOCATOR_MIB))
        model = shared.intervention.build(args, torch.device('cuda'))
        projection = shared.make_projection(model, 'cuda')
        heads = heads_for(model, 'cuda')
        checkpoint = OUT/'readout.pt'
        if shared.sha(checkpoint) != shared.read(OUT/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Fitted head checkpoint changed')
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        for arm, head in heads.items():
            head.load_state_dict(weights[arm])
            head.eval()
        reader = shared.readout
        reader.OUT, reader.ARMS = OUT, ARMS
        reader.frozen_forward = lambda m,p,x: shared.frozen(m,p,x,'cuda')
        reader.pair_results = comparison
        results = {f'{ds.dataset_name}_322': reader.public_benchmark(model, projection, heads, ds, 322, args.workers)
                   for ds in shared.retrieval.benchmark_datasets(322)}
        hard = {a: shared.read(OUT/'pitts30k-val_322'/f'{a}.json')['outcomes'] for a in ARMS}
        hard = {a: [values[i] for i in subset] for a,values in hard.items()}
        subgroup = dict(queries=len(subset), counts={a: sum(v) for a,v in hard.items()},
            hard_rank_vs={a: shared.exact_paired(hard[a],hard['hard_rank']) for a in ('boq','retrieval')})
        shared.write(OUT/'comparison.json', dict(metrics=results, pitts_yaw_subset=subgroup, exploratory=True))
        shared.write(OUT/'progress.json', dict(phase='complete'))
        shared.seal(OUT)


def main(stage):
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args = shared.rules.settings(True)
        _, _, source = shared.rules.context(args)
        schedule = source['config']['schedule'][:BATCHES]
        cache = shared.context.CACHE_SOURCE/'contract.json'
        if (schedule != shared.read(cache)['train_schedule'][:BATCHES]
                or shared.read(cache)['a1'] != shared.sha(shared.budget.ARM/'completed.json')):
            raise ValueError('Frozen cache schedule or A1 identity changed')
        subset = shared.audit_query_subset()
        training_code = shared.code_hash(Path(__file__))
        if stage == 'evaluate' and (OUT/'readout.pt').is_file():
            recorded_code = shared.read(OUT/'contract.json')['code']
            if recorded_code == FITTED_TRAINING_CODE:
                training_code = recorded_code
        shared.open_contract(OUT, dict(code=training_code,
            cache=shared.sha(cache), prior_eval=shared.sha(shared.OUT/'completed.json'), arms=list(ARMS),
            batches=BATCHES, steps=STEPS, value_cap=VALUE_CAP, min_metres=MIN_METRES,
            threshold=NEAR_MARGIN, rank_weight=RANK_WEIGHT, temperature=TEMPERATURE, subset=subset), True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
        elif stage == 'train':
            train(args, schedule)
        else:
            evaluate(args, subset)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('train', 'evaluate'), default='train')
    main(parser.parse_args().stage)
