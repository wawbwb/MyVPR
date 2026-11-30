"""Exploratory fixed-weight evidence ranking, without fitting weights or thresholds."""
import argparse
from collections import OrderedDict
import hashlib
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.candidate_set_screen import read,write,sha,load_npz,official,image,complete
from scripts.adaptive_pair_budget import verified
from scripts.train_consensus import restore_trainable
from src.models.consensus_matching import ConsensusPair

METRICS=('cosine_max','grid_coherence','learned_bias_support','shuffled_bias_support','neighborhood_excess')


def grid_coherence(matches):
    """Fraction of adjacent source pairs whose target displacement differs by <=1 patch.

    Translation-like diagnostic only: no rotation/scale invariance claim. Row-major grids.
    """
    import torch
    n=matches.shape[-1];side=math.isqrt(n)
    if side*side!=n or side<2:raise ValueError('Expected square grid >=2')
    coords=torch.stack((matches//side,matches%side),-1).reshape(-1,side,side,2)
    horizontal=coords[:,:,1:]-coords[:,:,:-1]
    vertical=coords[:,1:]-coords[:,:-1]
    h=(horizontal-horizontal.new_tensor([0,1])).abs().amax(-1)<=1
    v=(vertical-vertical.new_tensor([1,0])).abs().amax(-1)<=1
    # Constant correspondences are not spatial evidence, despite being within tolerance.
    h=h & horizontal.abs().sum(-1).gt(0);v=v & vertical.abs().sum(-1).gt(0)
    return (h.float().mean()+v.float().mean())/2


def pair_evidence(match,state):
    import torch
    from torch.nn import functional as F
    x,y=state;a=match.norm(x[:,1:]);b=match.norm(y)
    cosine=F.normalize(a,dim=-1)@F.normalize(b,dim=-1).transpose(1,2)
    result=dict(cosine_max=float((cosine.max(-1).values.mean()+cosine.max(-2).values.mean())/2),
        grid_coherence=float((grid_coherence(cosine.argmax(-1))+grid_coherence(cosine.argmax(-2)))/2))
    raw=match.key(a)@match.key(b).transpose(1,2)/math.sqrt(match.key.out_features)
    p=raw.softmax(-1);q=raw.transpose(1,2).softmax(-1)
    old=match.mode
    try:
        for mode,key in [('spatial','learned_bias_support'),('shuffled','shuffled_bias_support')]:
            match.mode=mode
            bias=(match.contextual_bias(raw)+match.contextual_bias(raw.transpose(1,2)).transpose(1,2))/2
            forward=(p*(bias-bias.mean(-1,keepdim=True))).sum(-1).mean()
            bt=bias.transpose(1,2)
            backward=(q*(bt-bt.mean(-1,keepdim=True))).sum(-1).mean()
            result[key]=float((forward+backward)/2)
    finally:match.mode=old
    result['neighborhood_excess']=result['learned_bias_support']-result['shuffled_bias_support']
    return result


def candidate_statistics(values,labels,base):
    values=np.asarray(values);labels=np.asarray(labels,dtype=bool);base=np.asarray(base)
    if not labels.any() or labels.all():raise ValueError('Need both positive and negative candidates')
    # Choose reference positive/negative by frozen scores, NEVER by diagnostic scores.
    pi=int(np.flatnonzero(labels)[base[labels].argmax()]);ni=int(np.flatnonzero(~labels)[base[~labels].argmax()])
    difference=values[labels,None]-values[None,~labels]
    rank=np.argsort(-values,kind='stable')
    return dict(top1_correct=bool(labels[rank[0]]),best_positive_rank=int(np.flatnonzero(labels[rank])[0]+1),
        positive_negative_auc=float(((difference>0)+.5*(difference==0)).mean()),
        frozen_selected_positive=pi,frozen_selected_negative=ni,
        selected_margin=float(values[pi]-values[ni]),
        selected_positive_vs_all_negatives=float(values[pi]-values[~labels].max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,val in [('run','logs/consensus/spatial_screen_v1'),('output','doc/consensus_evidence_v1'),
                    ('plan','doc/candidate_hard_plan_v1'),('cache','.cache/candidate_hard_v1'),
                    ('gsv-root','datasets/gsv_cities'),('official-repo','/home/wt/workspace/Pair-VPR-official'),
                    ('audit','doc/pairvpr_official_paired_audit_v1')]:p.add_argument('--'+key,type=Path,default=Path(val))
    args=p.parse_args()
    import torch
    from tqdm import tqdm
    torch.set_num_threads(4)
    if args.output.exists():raise FileExistsError('Choose a fresh output directory')
    print('Verify completed run and fixed data; no training...',flush=True)
    for d in (args.run,args.plan,args.cache/'dev'):verified(d)
    contract=read(args.run/'contract.json');plan=read(args.plan/'contract.json')['plan']
    if contract['mode']!='spatial' or contract['smoke']:raise ValueError('Expected full spatial run')
    for d in (args.plan,args.cache/'dev'):
        if contract['sources'][str(d)]!=sha(d/'completed.json'):raise ValueError('Source mismatch')
    initial=read(args.run/'validation_epoch00.json');last={r['query']:r for r in read(args.run/'validation_epoch03.json')}
    errors=[r['query'] for r in initial if not r['correct'] and r['reachable']]
    correct=[r['query'] for r in initial if r['correct']]
    controls=[]
    for qi in sorted(correct,key=lambda qi:hashlib.sha256(f'consensus-evidence-control42:{qi}'.encode()).hexdigest()):
        labels=load_npz(args.cache/'dev'/'pairs'/f'{qi:06d}.npz')['labels']
        if labels.any() and (~labels).any():controls.append(qi)
        if len(controls)==64:break
    if len(controls)!=64:raise ValueError('Insufficient mixed-label correct controls')
    regressions=[qi for qi in correct if not last[qi]['correct']]
    groups=dict(reachable_errors=errors,hashed_correct_controls=controls,spatial_regressions=regressions)
    queries=list(dict.fromkeys(errors+controls+regressions))
    base,identity=official(args)
    if identity!=read(args.cache/'dev'/'contract.json')['official']:raise ValueError('Official identity mismatch')
    model=ConsensusPair(base,'spatial').cuda().eval()
    for param in base.dec_blocks[-1].parameters():param.requires_grad_(True)
    ck=torch.load(args.run/'last.pt',map_location='cpu',weights_only=True)
    if ck['state']['epoch']!=3 or ck['state']['contract_sha256']!=sha(args.run/'contract.json'):raise ValueError('Checkpoint mismatch')
    restore_trainable(model,ck['parameters'])
    args.output.mkdir(parents=True)
    write(args.output/'contract.json',dict(groups=groups,queries=queries,metrics=METRICS,
        run_sha256=sha(args.run/'completed.json'),checkpoint_sha256=sha(args.run/'last.pt'),script_sha256=sha(Path(__file__)),
        scope='Label-stratified exploratory mechanism audit on exposed GSV dev; not a new retrieval method or generalization test',
        policy='All fixed top20; higher-is-better metrics, no fitting, sign reversal, coefficient/threshold search; controls hash-selected before evidence extraction; groups may overlap'))
    records=plan['dev']['database']+plan['dev']['queries'];memo=OrderedDict();chunks={}
    def dense(index):
        if index in memo:memo.move_to_end(index);return memo[index].cuda()
        start=index//128*128
        if start not in chunks:chunks[start]=load_npz(args.cache/'dev'/'global'/f'{start:07d}.npz')
        z=chunks[start];x,_=image(args.gsv_root,records[index],str(z['hashes'][index-start]))
        f,g=base(x[None].cuda(),None,'global')
        if not np.allclose(g[0].cpu().numpy(),z['vectors'][index-start],atol=2e-5,rtol=2e-4):raise ValueError('Encoder mismatch')
        memo[index]=f.cpu()
        if len(memo)>64:memo.popitem(last=False)
        return f
    rows=[];max_error=0.
    with torch.inference_mode():
        for qi in tqdm(queries,desc='Candidate neighborhood evidence'):
            z=load_npz(args.cache/'dev'/'pairs'/f'{qi:06d}.npz');q=dense(len(plan['dev']['database'])+qi)
            values={k:[] for k in METRICS};native=[]
            for di in z['candidates']:
                d=dense(int(di));evs=[];score=0.
                for left,right in ((q,d),(d,q)):
                    state=model.prefix(left,right);evs.append(pair_evidence(model.match,state))
                    score+=float(model.finish(state)[0].item())
                native.append(score)
                for k in METRICS:values[k].append((evs[0][k]+evs[1][k])/2)
            max_error=max(max_error,float(np.max(np.abs(np.array(native)-last[qi]['scores']))))
            if not np.allclose(native,last[qi]['scores'],atol=1e-4,rtol=1e-4):raise ValueError('Native score reproduction failed')
            values['frozen_score']=z['base'].tolist();values['trained_score']=native
            stats={k:candidate_statistics(v,z['labels'],z['base']) for k,v in values.items()}
            rows.append(dict(query=qi,candidates=z['candidates'].tolist(),labels=z['labels'].tolist(),evidence=values,metrics=stats))
            write(args.output/'progress.json',dict(done=len(rows),total=len(queries)))
    summary=dict(native_max_error=max_error,unique_queries=len(rows),groups={})
    for group,ids in groups.items():
        selected=[r for r in rows if r['query'] in ids];metrics={}
        for k in (*METRICS,'frozen_score','trained_score'):
            m=[r['metrics'][k] for r in selected]
            metrics[k]=dict(top1_correct=sum(v['top1_correct'] for v in m),
                selected_margin_positive=sum(v['selected_margin']>0 for v in m),
                selected_positive_beats_all_negatives=sum(v['selected_positive_vs_all_negatives']>0 for v in m),
                mean_query_auc=float(np.mean([v['positive_negative_auc'] for v in m])) if m else None,
                mean_best_positive_rank=float(np.mean([v['best_positive_rank'] for v in m])) if m else None)
        summary['groups'][group]=dict(queries=len(selected),metrics=metrics)
    write(args.output/'per_query.json',rows);write(args.output/'summary.json',summary)
    write(args.output/'progress.json',dict(phase='complete'));complete(args.output);print(summary)


if __name__=='__main__':main()
