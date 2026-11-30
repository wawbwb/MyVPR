"""Decompose hard-rank gains using sealed 322px descriptor shards, on CPU only."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.chapter3_resume_cpu_eval import load_shards, metadata, SOURCE as EVALUATOR
from scripts.conv_official_boq import benchmark_datasets
from scripts.train_slgd import code_hash, read, seal, sha, verify, write

RUN = Path('logs/chapter3_hard_rank_recovery_v2')
OUT = RUN.parent / 'chapter3_hard_rank_margin_audit_v1'
ARMS = ('cross_ms', 'cross_rank')
SIZE = 322


def extrema(scores, ground_truth, fixed=None):
    if len(ground_truth) != len(scores):
        raise ValueError('Ground truth and scores differ')
    p, n, pi, ni, fp, fn = [], [], [], [], [], []
    for index, (row, ids) in enumerate(zip(scores, ground_truth)):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if not len(ids) or (ids < 0).any() or (ids >= len(row)).any():
            raise ValueError('Missing or invalid positive candidates')
        pos = ids[int(row[ids].argmax())]
        p.append(float(row[pos]))
        pi.append(int(pos))
        if fixed is not None:
            fp.append(float(row[fixed['positive_id'][index]]))
            fn.append(float(row[fixed['negative_id'][index]]))
        row[ids] = -torch.inf
        neg = int(row.argmax())
        if not bool(torch.isfinite(row[neg])):
            raise ValueError('Missing negative candidates')
        n.append(float(row[neg]))
        ni.append(neg)
    return dict(positive=p, negative=n, positive_id=pi, negative_id=ni,
                baseline_positive_score=fp, baseline_negative_score=fn)


@torch.inference_mode()
def score(features, ds, report, fixed=None):
    values = torch.from_numpy(features)
    db, queries = values[:ds.num_references], values[ds.num_references:]
    old = np.asarray(report['predictions'])
    if len(queries) != len(ds.ground_truth) or old.shape != (len(queries), 20):
        raise ValueError('Unexpected frozen query population')
    result = {}
    for start in range(0, len(queries), 64):
        part = queries[start:start+64] @ db.T
        end = start + len(part)
        if not np.array_equal(part.topk(20, dim=1).indices.numpy(), old[start:end]):
            raise ValueError(f'Sealed Top-20 mismatch at rows {start}:{end}')
        take = None if fixed is None else {k: fixed[k][start:end] for k in ('positive_id', 'negative_id')}
        for key, seq in extrema(part, ds.ground_truth[start:end], take).items():
            result.setdefault(key, []).extend(seq)
    return result


def describe(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values))) if len(values) else None


def compare(base, candidate, before, after):
    b, c = (np.asarray(x, dtype=bool) for x in (before, after))
    dpos = np.asarray(candidate['positive']) - base['positive']
    dneg = np.asarray(candidate['negative']) - base['negative']
    dmargin = dpos-dneg
    fixed_pos = np.asarray(candidate['baseline_positive_score'])-base['positive']
    fixed_neg = np.asarray(candidate['baseline_negative_score'])-base['negative']
    changed_pos = np.asarray(base['positive_id']) != candidate['positive_id']
    changed_neg = np.asarray(base['negative_id']) != candidate['negative_id']
    margin = np.asarray(base['positive'])-base['negative']
    after_margin = np.asarray(candidate['positive'])-candidate['negative']
    if not np.all((b == (margin>0)) | (margin==0)) or not np.all((c == (after_margin>0)) | (after_margin==0)):
        raise ValueError('Margin sign inconsistent with sealed R@1 outside ties')
    masks = dict(all=np.ones(len(b), bool), baseline_incorrect=~b, baseline_correct=b,
                 corrected=~b & c, regressed=b & ~c,
                 baseline_within_0_001=np.abs(margin)<=.001)
    summaries = {}
    for label, mask in masks.items():
        summaries[label] = dict(n=int(mask.sum()), delta_positive=describe(dpos[mask]),
                                delta_negative=describe(dneg[mask]), delta_margin=describe(dmargin[mask]),
                                delta_fixed_positive=describe(fixed_pos[mask]),
                                delta_fixed_negative=describe(fixed_neg[mask]),
                                positive_switches=int(changed_pos[mask].sum()),
                                negative_switches=int(changed_neg[mask].sum()),
                                margin_increases=int((dmargin[mask]>1e-6).sum()),
                                margin_decreases=int((dmargin[mask]<-1e-6).sum()))
    cases = []
    for label in ('corrected', 'regressed'):
        for i in np.flatnonzero(masks[label]).tolist():
            cases.append(dict(query=i, kind=label, before_margin=float(margin[i]),
                              after_margin=float(after_margin[i]), delta_positive=float(dpos[i]),
                              delta_negative=float(dneg[i]), delta_fixed_positive=float(fixed_pos[i]),
                              delta_fixed_negative=float(fixed_neg[i]),
                              before_positive_id=base['positive_id'][i], before_negative_id=base['negative_id'][i],
                              after_positive_id=candidate['positive_id'][i], after_negative_id=candidate['negative_id'][i]))
    return dict(base_correct=int(b.sum()), rank_correct=int(c.sum()), groups=summaries, cases=cases)


def run():
    aggregate = RUN/'train_aggregate'
    source = verify(aggregate)
    folders = {arm: RUN/f'train_{arm}' for arm in ARMS}
    for arm, folder in folders.items():
        verify(folder)
        if sha(folder/'completed.json') != source['completed'][arm]:
            raise ValueError('Training results are not the ones in the sealed summary')
    OUT.mkdir(exist_ok=False)
    write(OUT/'contract.json',dict(size=SIZE, arms=list(ARMS), training=False, gpu=False,
        audit_sha256=code_hash(Path(__file__)), aggregate_seal_sha256=sha(aggregate/'completed.json'),
        arm_seals={arm:sha(folder/'completed.json') for arm,folder in folders.items()}))
    summary = {}
    for ds in benchmark_datasets(SIZE):
        tag = f'{ds.dataset_name}_{SIZE}'
        measurements, reports = {}, {}
        for arm, folder in folders.items():
            print('CHECK_AND_SCORE',tag,arm,flush=True)
            report = read(folder/f'{tag}.json')
            shards = folder/'descriptor_shards'/tag
            identity = report['evaluation_identity']
            if (read(shards/'identity.json') != identity or identity['dataset'] != metadata(ds)
                    or identity['source_sha256'] != code_hash(EVALUATOR)
                    or identity['parameters_sha256'] != read(folder/'summary.json')['final_parameter_sha256']
                    or identity['method'] != 'cpu_fp32_dot_product_query_blocks' or identity['block'] != 64):
                raise ValueError('Descriptor identity mismatch')
            features = np.empty((len(ds), 12288),dtype=np.float32)
            if load_shards(shards,len(ds),features) != len(ds):
                raise ValueError('Missing descriptor shards')
            measurements[arm] = score(features,ds,report,measurements.get(ARMS[0]))
            reports[arm] = report
            del features
        before, after = (reports[arm]['outcomes'] for arm in ARMS)
        summary[tag] = compare(*(measurements[a] for a in ARMS),before,after)
        write(OUT/f'{tag}.json',dict(arms=measurements, outcomes=dict(zip(ARMS,(before,after)))))
        print('DONE',tag,summary[tag]['base_correct'],summary[tag]['rank_correct'],flush=True)
    write(OUT/'summary.json',summary)
    seal(OUT)


if __name__ == '__main__':
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(4)
    run()
