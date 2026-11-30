"""Fixed-weight, full-dev mechanism audit; not retrained ablation or tuning."""
import argparse
from collections import OrderedDict
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.candidate_set_screen import read,write,sha,load_npz,official,image,complete
from scripts.adaptive_pair_budget import verified
from scripts.train_consensus import restore_trainable
from src.models.consensus_matching import ConsensusPair


def interventions(match,state):
    import torch
    x,y=state;a=match.norm(x[:,1:]);b=match.norm(y)
    raw=match.key(a)@match.key(b).transpose(1,2)/math.sqrt(match.key.out_features)
    old=match.mode
    try:
        biases={}
        for mode in ('spatial','shuffled'):
            match.mode=mode
            biases[mode]=(match.contextual_bias(raw)+match.contextual_bias(raw.transpose(1,2)).transpose(1,2))/2
    finally:match.mode=old
    biases['zero_context']=torch.zeros_like(raw)
    states={'bypass':state};probs={}
    for name,bias in biases.items():
        p=(raw+bias).softmax(-1);q=(raw+bias).transpose(1,2).softmax(-1)
        dx=match.output(p@match.value(b));dy=match.output(q@match.value(a))
        states[name]=(torch.cat([x[:,:1],x[:,1:]+dx],1),y+dy);probs[name]=(p,q)
    stats={}
    for name in ('zero_context','shuffled'):
        stats[name+'_attention_tv']=float(sum((u-v).abs().sum(-1).mean() for u,v in zip(probs['spatial'],probs[name]))/4)
    bias=biases['spatial']
    stats['bias_abs_mean']=float(bias.abs().mean())
    stats['bias_row_centered_rms']=float((bias-bias.mean(-1,keepdim=True)).square().mean().sqrt())
    stats['patch_update_relative_l2']=float((states['spatial'][0][:,1:]-x[:,1:]).norm()/x[:,1:].norm().clamp_min(1e-12))
    return states,stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,val in [('run','logs/consensus/spatial_screen_v1'),('output','doc/consensus_intervention_v1'),
                    ('plan','doc/candidate_hard_plan_v1'),('cache','.cache/candidate_hard_v1'),
                    ('gsv-root','datasets/gsv_cities'),('official-repo','/home/wt/workspace/Pair-VPR-official'),
                    ('audit','doc/pairvpr_official_paired_audit_v1')]:p.add_argument('--'+key,type=Path,default=Path(val))
    args=p.parse_args()
    import torch
    from tqdm import tqdm
    torch.set_num_threads(4)
    if args.output.exists():raise FileExistsError('Choose a fresh output directory')
    print('Verifying completed spatial run and original data...',flush=True)
    verified(args.run);verified(args.plan);verified(args.cache/'dev')
    contract=read(args.run/'contract.json');plan=read(args.plan/'contract.json')['plan']
    if contract['mode']!='spatial' or contract['smoke']:raise ValueError('Expected full spatial run')
    for d in (args.plan,args.cache/'dev'):
        if contract['sources'][str(d)]!=sha(d/'completed.json'):raise ValueError('Data identity mismatch')
    base,identity=official(args)
    if identity!=read(args.cache/'dev'/'contract.json')['official']:raise ValueError('Official identity mismatch')
    model=ConsensusPair(base,'spatial').cuda().eval()
    for param in base.dec_blocks[-1].parameters():param.requires_grad_(True)
    ck=torch.load(args.run/'last.pt',map_location='cpu',weights_only=True)
    if ck['state']['epoch']!=3 or ck['state']['contract_sha256']!=sha(args.run/'contract.json'):raise ValueError('Checkpoint mismatch')
    restore_trainable(model,ck['parameters'])
    expected={r['query']:r for r in read(args.run/'validation_epoch03.json')}
    args.output.mkdir(parents=True)
    write(args.output/'contract.json',dict(run_sha256=sha(args.run/'completed.json'),checkpoint_sha256=sha(args.run/'last.pt'),
        script_sha256=sha(Path(__file__)),queries=contract['dev'],scope='Fixed epoch3 spatial weights, full exposed GSV dev; sensitivity only, not retrained controls'))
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
    rows=[];stats_sum={};directions=0;max_error=0.
    names=('spatial','zero_context','shuffled','bypass')
    with torch.inference_mode():
        for qi in tqdm(contract['dev'],desc='Fixed-weight neighborhood interventions'):
            z=load_npz(args.cache/'dev'/'pairs'/f'{qi:06d}.npz');q=dense(len(plan['dev']['database'])+qi)
            scores={name:[] for name in names}
            for di in z['candidates']:
                d=dense(int(di));values={name:0. for name in names}
                for left,right in ((q,d),(d,q)):
                    states,stats=interventions(model.match,model.prefix(left,right));directions+=1
                    for k,v in stats.items():stats_sum[k]=stats_sum.get(k,0.)+v
                    for name,state in states.items():values[name]+=float(model.finish(state,bypass=True)[0].item())
                for name in names:scores[name].append(values[name])
            error=float(np.max(np.abs(np.array(scores['spatial'])-expected[qi]['scores'])));max_error=max(error,max_error)
            if not np.allclose(scores['spatial'],expected[qi]['scores'],atol=1e-4,rtol=1e-4):raise ValueError('Native score reproduction failed')
            outcomes={name:dict(top1=int(np.argmax(s)),correct=bool(z['labels'][np.argmax(s)]),scores=s) for name,s in scores.items()}
            rows.append(dict(query=qi,variants=outcomes))
            if len(rows)%32==0:write(args.output/'progress.json',dict(done=len(rows),total=len(contract['dev'])))
    report=dict(queries=len(rows),native_max_error=max_error,mean_pair_direction_stats={k:v/directions for k,v in stats_sum.items()},variants={})
    for name in names:
        fixes=[r['query'] for r in rows if not r['variants']['spatial']['correct'] and r['variants'][name]['correct']]
        losses=[r['query'] for r in rows if r['variants']['spatial']['correct'] and not r['variants'][name]['correct']]
        delta=np.array([np.array(r['variants'][name]['scores'])-r['variants']['spatial']['scores'] for r in rows])
        report['variants'][name]=dict(correct=sum(r['variants'][name]['correct'] for r in rows),
            corrections_vs_native=fixes,regressions_vs_native=losses,
            top1_changed=sum(r['variants'][name]['top1']!=r['variants']['spatial']['top1'] for r in rows),
            score_abs_delta_mean=float(np.abs(delta).mean()),score_abs_delta_max=float(np.abs(delta).max()),
            within_query_delta_range_mean=float(np.ptp(delta,axis=1).mean()))
    write(args.output/'per_query.json',rows);write(args.output/'summary.json',report)
    write(args.output/'progress.json',dict(phase='complete'));complete(args.output);print(report)


if __name__=='__main__':main()
