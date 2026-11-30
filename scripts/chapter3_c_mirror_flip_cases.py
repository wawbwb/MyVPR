"""Audit exact-score flips and render original street views with heading differences."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_mirror_alignment as m
s=m.s
OUT=Path('logs/chapter3_c_mirror_flip_cases_v1')


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.06)
    assert torch.cuda.mem_get_info()[0]>1800*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    s.verify(m.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(m.OUT/'completed.json')),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    f=m.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(f)==s.read(m.OUT/'contract.json')['bank']
    bank=torch.load(f,mmap=True,weights_only=True)
    p=torch.unique(torch.cat(bank['batches'][:64])//4)
    p=p[np.random.default_rng(42).permutation(len(p))]
    gal=torch.arange(len(bank['values'])//4)
    gal=gal[~torch.isin(gal,p[:int(.6*len(p))])]
    rows=(4*gal[:,None]+torch.arange(4)).flatten()
    old=np.load(m.OUT/'ranks.npz')
    def score(v):
        db=v[3::4].cuda()
        q=v.reshape(len(gal),4,-1)[:,:3].reshape(-1,v.shape[1])
        return torch.cat([(x.cuda()@db.T).cpu() for x in q.split(64)])
    a=score(bank['values'][rows])
    b=score(torch.cat([torch.load(m.OUT/f'shard_{i:02}.pt',mmap=True,weights_only=True)['mirror'] for i in range(35)]))
    c=(a+b)*.5
    truth=torch.arange(len(gal)).repeat_interleave(3)
    for mat,key in [(a,'base'),(b,'mirror')]:
        assert np.array_equal(m.prev.ranks(mat,truth),old[key])
    records=[]
    for i in torch.where((a.argmax(1)==truth)!=(c.argmax(1)==truth))[0].tolist():
        p=int(truth[i])
        fixed=int(c[i].argmax())==p
        n=int((a if fixed else c)[i].argmax())
        r=dict(q=4*int(gal[p])+i%3,p=4*int(gal[p])+3,n=4*int(gal[n])+3,
               split='cal' if old['cal'][i] else 'test',role='fixed' if fixed else 'lost')
        for key,v in [('original',a),('mirror',b),('mean',c)]:
            r[key]=[float(v[i,p]),float(v[i,n]),float(v[i,p]-v[i,n])]
        records.append(r)
    args=s.rules.settings(True)
    labels={int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=m.freq.audit.MatchedPlaces(m.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    images,heading={},{}
    for place in sorted({r[k]//4 for r in records for k in ('q','p','n')}):
        imgs,_,meta=ds[labels[place]]
        for v,x in enumerate(imgs):
            row=4*place+v
            torch.testing.assert_close(meta['coordinates'][v],bank['coords'][row],atol=0,rtol=0)
            rgb=x*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None]
            images[row]=Image.fromarray((rgb.permute(1,2,0).clamp(0,1)*255).round().byte().numpy())
            heading[row]=float(meta['headings'][v])
    summary={}
    for split,role,total in [('cal','fixed',2),('cal','lost',5),('test','fixed',16),('test','lost',13)]:
        group=[r for r in records if (r['split'],r['role'])==(split,role)]
        assert len(group)==total
        for r in group:
            h1,h2=heading[r['q']],heading[r['p']]
            r['positive_heading_delta']=abs((h1-h2+180)%360-180) if all(0<=h<=360 for h in [h1,h2]) else None
        h=[r['positive_heading_delta'] for r in group if r['positive_heading_delta'] is not None]
        summary[split+'_'+role]=dict(queries=len(group),places=len({r['q']//4 for r in group}),
                   headings=len(h),median_heading=float(np.median(h)) if h else None,
                   at_least_90=sum(v>=90 for v in h),median_margins=[float(np.median([r[k][2] for r in group])) for k in ('original','mirror','mean')])
        for i in range(0,len(group),4):
            sub=group[i:i+4]
            page=Image.new('RGB',(612,177*len(sub)),'white')
            draw=ImageDraw.Draw(page)
            for j,r in enumerate(sub):
                y=j*177
                draw.text((2,y),f"{split} {role}   Q {r['q']}  |  positive {r['p']}  |  rival {r['n']}    margins {r['original'][2]:+.3f} / {r['mirror'][2]:+.3f}",fill='black')
                for idx,k in enumerate(('q','p','n')):
                    page.paste(images[r[k]].resize((158,158)),(idx*204+18,y+17))
            page.save(OUT/f'{split}_{role}_{i//4}.jpg',quality=92)
    s.write(OUT/'cases.json',records)
    s.write(OUT/'summary.json',summary)
    s.seal(OUT)
    s.verify(OUT)
    print(summary,flush=True)


if __name__=='__main__':
    main()
