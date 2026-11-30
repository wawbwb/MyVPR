"""Paired complementarity screen on archived top-20 lists, without fitting on public labels."""
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_database_graph as graph

s=graph.shared
OTHER=Path('logs/resnet_module_transfer_v1/baseline')
OUT=Path('logs/chapter3_c_backbone_complement_v1')


def winner(a,b,weight):
    scores={int(j):1/(i+2) for i,j in enumerate(a)}
    for i,j in enumerate(b):
        scores[int(j)]=scores.get(int(j),0.)+weight/(i+2)
    return max(scores,key=scores.get)


def evaluate(ds):
    name=ds.dataset_name
    folder=graph.PUBLIC/(name+'_322')
    assert s.verify(folder)['data']==s.retrieval.metadata(ds)
    a=s.read(folder/'boq.json')
    b=s.read(OTHER/(name+'_320.json'))
    paths=np.concatenate((ds.dbImages,ds.qImages))
    assert hashlib.sha256('\n'.join(map(str,paths)).encode()).hexdigest()==b['image_order_sha256']
    left,right=np.array(a['predictions']),np.array(b['predictions'])
    assert left.shape==right.shape==(len(ds.ground_truth),20)
    shuffled=right[np.random.default_rng(42).permutation(len(right))]
    rows={k:[] for k in ('base','resnet','oracle','weighted','equal','shuffled')}
    for la,lb,ls,gt in zip(left,right,shuffled,ds.ground_truth):
        ba,bb=la[0] in gt,lb[0] in gt
        for k,v in [('base',ba),('resnet',bb),('oracle',ba or bb),
                    ('weighted',winner(la,lb,.5) in gt),('equal',winner(la,lb,1.) in gt),
                    ('shuffled',winner(la,ls,.5) in gt)]:
            rows[k].append(bool(v))
    assert rows['base']==a['outcomes'] and rows['resnet']==b['outcomes']
    def summary(rr):
        return {k:dict(correct=sum(v),paired=s.exact_paired(rr['base'],v)) for k,v in rr.items()}
    result=dict(all=summary(rows))
    if name.startswith('pitts'):
        ix=s.audit_query_subset()
        result['yaw']=summary({k:[v[i] for i in ix] for k,v in rows.items()})
    s.write(OUT/(name+'.json'),dict(outcomes=rows,result=result))
    return result


def main():
    os.chdir(ROOT)
    s.verify(OTHER)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),baseline=s.sha(OTHER/'completed.json'),
                    source=s.sha(graph.PUBLIC/'completed.json'),weights=[.5,1.],offset=1,seed=42),True)
    results={ds.dataset_name:evaluate(ds) for ds in s.retrieval.benchmark_datasets(322)}
    s.write(OUT/'comparison.json',results)
    s.seal(OUT)
    s.verify(OUT)
    for tag,groups in results.items():
        for group,r in groups.items():
            print(tag,group,{k:[v['correct'],len(v['paired']['corrections']),len(v['paired']['regressions']),v['paired']['exact_two_sided_p']] for k,v in r.items()})


if __name__=='__main__':
    main()
