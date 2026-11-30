"""Decompose every aligned Top-1 flip against the same gallery rival for all arms."""
import os
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_repeat_align_descriptor as study
s=study.s
OUT=Path('logs/chapter3_c_align_flip_audit_v1')


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.05)
    assert torch.cuda.mem_get_info()[0]>1700*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    s.verify(study.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(study.OUT/'completed.json')),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        print(s.read(OUT/'summary.json'))
        return
    path=study.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(study.OUT/'contract.json')['bank']
    bank=torch.load(path,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    train=p[:int(.6*len(p))]
    gal=torch.arange(len(bank['values'])//4)
    gal=gal[~torch.isin(gal,train)]
    qrows=(4*gal[:,None]+torch.arange(3)).flatten()
    refs=4*gal+3
    data={'base':bank['values'][(4*gal[:,None]+torch.arange(4)).flatten()]}
    parts=[torch.load(study.OUT/f'shard_{i:02}.pt',weights_only=True) for i in range(len(gal.split(80)))]
    for k in study.ARMS:
        data[k]=torch.cat([x[k] for x in parts])
    old=np.load(study.OUT/'ranks.npz')
    db={k:v[3::4].cuda() for k,v in data.items()}
    q={k:v.reshape(len(gal),4,-1)[:,:3].reshape(len(qrows),-1) for k,v in data.items()}
    beta=study.BETA
    records=[]
    for ids in torch.arange(len(qrows)).split(64):
        truth=(ids//3).cuda()
        idx=torch.arange(len(ids),device='cuda')
        raw={k:q[k][ids].cuda()@db[k].T for k in db}
        mix={k:(1-beta)*raw['base']+beta*raw[k] for k in study.ARMS}
        mix['base']=raw['base']
        top={k:v.argmax(1) for k,v in mix.items()}
        for k,v in mix.items():
            rank=1+(v>v[idx,truth,None]).sum(1)
            assert np.array_equal(rank.cpu().numpy(),old[k][ids.numpy()])
        gap=mix['base'].topk(2).values.diff(dim=1).abs().flatten()
        for i,g in enumerate(ids.tolist()):
            positive=int(truth[i])
            correct={k:int(v[i])==positive for k,v in top.items()}
            if correct['base']==correct['aligned']:
                continue
            role='lost' if correct['base'] else 'fixed'
            rival=int(top['aligned' if role=='lost' else 'base'][i])
            margin={k:float(v[i,positive]-v[i,rival]) for k,v in raw.items()}
            score=(1-beta)*margin['base']+beta*margin['aligned']
            assert abs(score-float(mix['aligned'][i,positive]-mix['aligned'][i,rival]))<1e-6
            baseline_rank=1+int((mix['base'][i]>mix['base'][i,rival]).sum())
            records.append(dict(query=int(qrows[g]),positive=int(refs[positive]),rival=int(refs[rival]),
                split='cal' if old['cal'][g] else 'test',role=role,baseline_rival_rank=baseline_rank,
                base_top2_gap=float(gap[i]),top={k:int(refs[int(v[i])]) for k,v in top.items()},
                correct=correct,base_contrib=(1-beta)*margin['base'],
                local_contrib={k:beta*margin[k] for k in study.ARMS},aligned_margin=score))
    summary={}
    for part in ('cal','test'):
        for role in ('lost','fixed'):
            rows=[r for r in records if (r['split'],r['role'])==(part,role)]
            def agrees(r,k):
                return r['top'][k]==r['top']['aligned']
            def pair_agrees(r,k):
                return (r['base_contrib']+r['local_contrib'][k]>0)==(role=='fixed')
            summary[part+'_'+role]=dict(n=len(rows),places=len({r['query']//4 for r in rows}),
               retrieval_same=sum(agrees(r,'retrieval') for r in rows),
               shuffled_same=sum(agrees(r,'shuffled') for r in rows),
               all_same=sum(agrees(r,'retrieval') and agrees(r,'shuffled') for r in rows),
               either_same=sum(agrees(r,'retrieval') or agrees(r,'shuffled') for r in rows),
               only_aligned_changes_correctness=sum(r['correct']['retrieval']==r['correct']['base'] and r['correct']['shuffled']==r['correct']['base'] for r in rows),
               same_rival_pair_all=sum(all(pair_agrees(r,k) for k in study.ARMS) for r in rows),
               rival_rank2=sum(r['baseline_rival_rank']==2 for r in rows),
               base_gap_median=float(np.median([r['base_top2_gap'] for r in rows])),
               median={k:float(np.median([r[k] for r in rows])) for k in ('base_contrib','aligned_margin')},
               local_median={k:float(np.median([r['local_contrib'][k] for r in rows])) for k in study.ARMS})
    s.write(OUT/'cases.json',records)
    s.write(OUT/'summary.json',summary)
    s.seal(OUT)
    s.verify(OUT)
    print(summary,flush=True)


if __name__=='__main__':
    main()
