"""Audit all calibration thresholds of the frozen GSV reliability heads."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch

from scripts import chapter3_c_reliability as run

OUT = Path('logs/chapter3_c_reliability_audit_v1')


def main():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    run.shared.verify(run.OUT)
    source = run.shared.read(run.OUT/'contract.json')
    plan = source['plan']
    inputs_file = run.OUT.with_name('chapter3_c_reliability_inputs_v1.npz')
    with np.load(inputs_file,allow_pickle=False) as z:
        candidates, global_scores = z['candidates'], z['global_scores']
    with np.load(run.OUT/'gsv_scores.npz',allow_pickle=False) as z:
        if not np.array_equal(candidates,z['candidates']):
            raise ValueError('Cached GSV candidate identities differ')
        x = run.inputs(global_scores,z['appearance'],z['geometry'])
    truth = candidates == np.asarray(plan['positive_gallery_indices'])[:,None]
    groups = np.asarray(plan['query_place_groups'])
    identities = np.unique(groups)
    np.random.default_rng(run.SEED).shuffle(identities)
    n = len(identities)
    splits = dict(train=np.isin(groups,identities[:int(.6*n)]),
                  calibration=np.isin(groups,identities[int(.6*n):int(.8*n)]),
                  validation=np.isin(groups,identities[int(.8*n):]))
    weights = torch.load(run.OUT/'reliability.pt',map_location='cpu',weights_only=True)
    results = {}
    for name, state in weights['models'].items():
        head = run.build(name)
        head.load_state_dict(state)
        head.eval()
        scores = run.predict(head,x,weights['mean'].numpy(),weights['std'].numpy())
        mask = splits['calibration']
        confidence = scores[mask].max(axis=1)
        challenger = scores[mask].argmax(axis=1)+1
        labels = truth[mask]
        gain = labels[np.arange(len(labels)),challenger].astype(int)-labels[:,0]
        order = np.argsort(-confidence,kind='stable')
        cumulative = gain[order].cumsum()
        ends = np.r_[np.flatnonzero(np.diff(confidence[order]) != 0),len(order)-1]
        best = int(cumulative[ends].max())
        threshold = None
        if best > 0:
            # Among equal-net rules, switch the fewest queries.
            k = int(ends[np.flatnonzero(cumulative[ends] == best)[0]])
            threshold = float(confidence[order[k]])
        results[name] = dict(best_nonempty_calibration_net=best,threshold=threshold,
            confidence_quantiles=np.quantile(confidence,[0,.5,1]).tolist(),
            validation=run.outcomes(scores[splits['validation']],truth[splits['validation']],threshold),
            original_threshold=weights['thresholds'][name])
    summary = dict(partitions={name:dict(places=len(np.unique(groups[mask])),queries=int(mask.sum()),
                        baseline_errors=int((~truth[mask,0]).sum()),
                        top5_reachable_errors=int((~truth[mask,0]&truth[mask].any(axis=1)).sum()))
                               for name,mask in splits.items()},all_threshold_audit=results)
    run.shared.open_contract(OUT,dict(code=run.shared.code_hash(Path(__file__)),
        source=run.shared.sha(run.OUT/'completed.json'),inputs=run.shared.sha(inputs_file)),True)
    run.shared.write(OUT/'summary.json',summary)
    run.shared.seal(OUT)
    print(summary,flush=True)


if __name__=='__main__':
    main()
