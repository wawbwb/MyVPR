"""Resume sealed hard-rank training with disk checkpoints for evaluation and CPU search."""
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts import chapter3_hard_rank as study
from scripts.conv_official_boq import POLICY as BENCHMARK, WEIGHT_SHA, benchmark_datasets
from scripts.train_slgd import code_hash, parameter_hash, read, sha, write
from src.hcen_plain_protocol import canonical_features
from src.official_adaptation import exact_paired

KS = (1, 5, 10, 20)
BATCH = 16
SHARD = 256
SOURCE = Path(__file__).resolve()


def cpu_retrieve(features, nref, ground_truth, query_chunk=64):
    values = torch.from_numpy(features)
    db = values[:nref]
    predictions = np.concatenate([(q @ db.T).topk(20, dim=1).indices.numpy()
                                  for q in values[nref:].split(query_chunk)])
    if len(predictions) != len(ground_truth):
        raise ValueError('Ground-truth population differs')
    hits = np.asarray([[np.isin(row[:k], gt).any() for k in KS]
                       for row, gt in zip(predictions, ground_truth)], dtype=bool)
    return dict(predictions=predictions.tolist(), outcomes=hits[:, 0].tolist(),
                correct=int(hits[:, 0].sum()), queries=len(hits),
                recall_k=list(KS), recall=hits.mean(0).tolist())


def metadata(ds):
    paths = hashlib.sha256()
    for path in ds.image_paths:
        paths.update(os.fsencode(path) + b'\0')
    labels = hashlib.sha256()
    for indices in ds.ground_truth:
        row = np.asarray(indices, dtype='<i8').reshape(-1)
        labels.update(len(row).to_bytes(8, 'little') + row.tobytes())
    return dict(images=len(ds), references=ds.num_references,
                paths=paths.hexdigest(), ground_truth=labels.hexdigest())


def validate_array(array, count):
    if array.shape != (count, 12288) or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError('Invalid descriptor shard')
    if np.max(np.abs(np.linalg.norm(array, axis=1)-1)) > 1e-4:
        raise ValueError('Invalid descriptor norms')


def paths(folder, start):
    return folder / f'{start:06}.npy', folder / f'{start:06}.json'


def load_shards(folder, total, destination=None):
    cursor = 0
    for start in range(0, total, SHARD):
        data, marker = paths(folder, start)
        if not marker.is_file():
            break
        count = min(SHARD, total-start)
        if read(marker) != dict(start=start, count=count, sha256=sha(data)):
            raise ValueError(f'Bad sealed shard: {data}')
        if destination is not None:
            array = np.load(data, allow_pickle=False)
            validate_array(array, count)
            destination[start:start+count] = array
        cursor += count
    if len(list(folder.glob('[0-9]*.json'))) != (cursor+SHARD-1)//SHARD:
        raise ValueError('Shard marker sequence has a gap')
    return cursor


@torch.inference_mode()
def encode(model, dataset, folder, output, tag, workers):
    cursor = load_shards(folder, len(dataset))
    if cursor == len(dataset):
        return
    loader = DataLoader(Subset(dataset, range(cursor, len(dataset))), batch_size=BATCH,
                        num_workers=workers)
    parts, start = [], cursor
    for images, indices in loader:
        if indices.tolist() != list(range(cursor, cursor+len(images))):
            raise ValueError('Unexpected image order')
        z = torch.cat([model.aggregate(*canonical_features(model.features(chunk)))[0]
                       for chunk in images.cuda().split(4)])
        parts.append(z.cpu().numpy())
        cursor += len(z)
        if cursor-start == SHARD or cursor == len(dataset):
            values = np.concatenate(parts)
            validate_array(values, cursor-start)
            data, marker = paths(folder, start)
            temporary = data.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, values, allow_pickle=False)
            temporary.replace(data)
            write(marker, dict(start=start, count=len(values), sha256=sha(data)))
            write(output/'progress.json', dict(phase='evaluation_encoding', dataset=tag,
                                                images=cursor, total=len(dataset)))
            print('ENCODE',tag,cursor,len(dataset),flush=True)
            start, parts = cursor, []


def evaluate(args, model, output, adapter=False):
    if not adapter:
        raise ValueError('Recovery evaluates completed adapters only')
    model.eval()
    frozen = parameter_hash(model)
    for size in BENCHMARK['eval_sizes']:
        for dataset in benchmark_datasets(size):
            tag = f'{dataset.dataset_name}_{size}'
            report_path = output/(tag+'.json')
            identity = dict(method='cpu_fp32_dot_product_query_blocks', block=64,
                            source_sha256=code_hash(SOURCE), parameters_sha256=frozen,
                            input_size=size, dataset=metadata(dataset), shard_images=SHARD)
            folder = output/'descriptor_shards'/tag
            folder.mkdir(parents=True, exist_ok=True)
            contract = folder/'identity.json'
            if contract.is_file():
                if read(contract) != identity:
                    raise ValueError('Evaluation shard identity differs')
            else:
                write(contract, identity)
            if report_path.is_file():
                if read(report_path)['evaluation_identity'] != identity:
                    raise ValueError('Evaluation report identity differs')
                continue
            encode(model, dataset, folder, output, tag, args.workers)
            write(output/'progress.json', dict(phase='evaluation_cpu_search', dataset=tag))
            features = np.empty((len(dataset), 12288), dtype=np.float32)
            if load_shards(folder, len(dataset), features) != len(dataset):
                raise ValueError('Missing evaluation descriptors')
            result = cpu_retrieve(features, dataset.num_references, dataset.ground_truth)
            del features
            old = read(args.root/'baseline'/(tag+'.json'))
            result.update(input_size=size, author_weight_sha256=WEIGHT_SHA,
                          preprocessing='Tensor bicubic antialias then ImageNet normalization',
                          evaluation_identity=identity,
                          paired=exact_paired(old['outcomes'], result['outcomes']))
            write(report_path,result)
            print('EVAL',tag,'correct',result['correct'],'R1',result['recall'][0],flush=True)


def aggregate(args):
    for arm in study.ARMS:
        folder = args.root / ('train_' + arm)
        for size in BENCHMARK['eval_sizes']:
            for dataset in ('msls-val', 'pitts30k-val'):
                row = read(folder/f'{dataset}_{size}.json')
                identity = row['evaluation_identity']
                if (identity['source_sha256'] != code_hash(SOURCE)
                        or identity['method'] != 'cpu_fp32_dot_product_query_blocks'):
                    raise ValueError('Unmatched evaluation backend or code')
    original_aggregate(args)


original_aggregate = study.aggregate
if __name__ == '__main__':
    # Leave sealed training code, old contracts and checkpoints untouched.
    if len(sys.argv) > 1 and sys.argv[1] == 'aggregate' and 'train' in sys.argv:
        study.aggregate = aggregate
    study.evaluate = evaluate
    study.main()
