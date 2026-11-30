"""Render all preselected discordant holdout cases; verify margins before drawing."""
import os
import sys
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_l12_local_evidence as audit
prev,s=audit.prev,audit.s
OUT=Path('logs/chapter3_c_local_case_review_v1')


def matches(a,b):
    sim=a@b.T
    value,j=sim.max(1)
    i=torch.arange(100,device=a.device)
    ok=sim.argmax(0)[j]==i
    i,j,v=i[ok],j[ok],value[ok].clamp_min(0)
    dx,dy=j%10-i%10,j//10-i//10
    support=((dx[:,None]-dx).abs()<=1)&((dy[:,None]-dy).abs()<=1)
    mass=(support*v).sum(1)
    sel=support[mass.argmax()]
    order=v[sel].argsort(descending=True)[:8]
    return float(mass.max()/100),list(zip(i[sel][order].tolist(),j[sel][order].tolist()))


def metres(a,b):
    la,lo=np.radians(a[:2])
    lb,lob=np.radians(b[:2])
    h=np.sin((lb-la)/2)**2+np.cos(la)*np.cos(lb)*np.sin((lob-lo)/2)**2
    return 6371000*2*np.arcsin(np.sqrt(h))


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    torch.cuda.set_per_process_memory_fraction(.055)
    assert torch.cuda.mem_get_info()[0]>1900*1024**2
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    s.verify(audit.OUT)
    s.open_contract(OUT,dict(code=s.code_hash(Path(__file__)),source=s.sha(audit.OUT/'completed.json')),True)
    if (OUT/'completed.json').exists():
        s.verify(OUT)
        return
    z=np.load(audit.OUT/'queries.npz')
    qs=z['q']
    gal=torch.tensor(np.unique(qs//4))
    bank=torch.load(prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    refs=4*gal+3
    selected=[]
    for role,sel in [('lost',(z['base']==1)&(z['fused']>1)&(z['diagnostic'][:,0]<0)),
                     ('fixed',(z['base']>1)&(z['fused']==1)&(z['diagnostic'][:,0]>0))]:
        for idx in np.flatnonzero(sel & ~z['cal']):
            q=int(qs[idx])
            pos=4*(q//4)+3
            sim=bank['values'][q].cuda()@bank['values'][refs].cuda().T
            sim[refs==pos]=-torch.inf
            selected.append((role,q,pos,int(refs[sim.argmax().item()]),idx))
    assert [sum(v[0]==k for v in selected) for k in ('lost','fixed')]==[11,8]
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    cap=prev.LayerCapture(model.visual.backbone,(12,))
    labels={int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=audit.MatchedPlaces(prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    patches,images={},{}
    for r in sorted({r for _,q,p,n,_ in selected for r in (q,p,n)}):
        im,_,meta=ds[labels[r//4]]
        im=im[r%4]
        torch.testing.assert_close(meta['coordinates'][r%4],bank['coords'][r],atol=0,rtol=0)
        _,x=cap(im[None].cuda())
        patches[r]=F.normalize(F.adaptive_avg_pool2d(x,(10,10)).flatten(2)[0].T,dim=1)
        rgb=im*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None]
        images[r]=Image.fromarray((rgb.clamp(0,1).permute(1,2,0)*255).round().byte().numpy())
    cap.close()
    rows=[]
    colors=['yellow','cyan','magenta','orange','lime','white','red','deepskyblue']
    for role,q,p,n,idx in selected:
        name=f'{role}_{q}'
        page=Image.new('RGB',(1140,615),'white')
        draw=ImageDraw.Draw(page)
        for j,r in enumerate((q,p,n)):
            page.paste(images[r],(285*j,22))
            draw.text((285*j+2,4),f'{["query","positive","A+B hardest negative"][j]} {r}',fill='black')
        scores=[]
        for j,r in enumerate((p,n)):
            score,links=matches(patches[q],patches[r])
            scores.append(score)
            offset=j*570
            page.paste(images[q],(offset,334))
            page.paste(images[r],(offset+285,334))
            draw.text((offset,314),f'{["positive","negative"][j]} consensus {score:.4f}',fill='black')
            for (a,b),color in zip(links,colors):
                x1=offset+14+28*(a%10)
                x2=offset+299+28*(b%10)
                y1=348+28*(a//10)
                y2=348+28*(b//10)
                draw.line((x1,y1,x2,y2),fill=color,width=1)
                for x,y in ((x1,y1),(x2,y2)):
                    draw.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='black')
        assert abs(scores[0]-scores[1]-z['diagnostic'][idx,0])<2e-5
        page.save(OUT/(name+'.jpg'),quality=91)
        rows.append(dict(name=name,q=q,p=p,n=n,margin=scores[0]-scores[1],negative_m=float(metres(bank['coords'][q].numpy(),bank['coords'][n].numpy()))))
    for role in ('lost','fixed'):
        group=[r for r in rows if r['name'].startswith(role)]
        for k in range(0,len(group),4):
            sub=group[k:k+4]
            canvas=Image.new('RGB',(864,155*len(sub)),'white')
            d=ImageDraw.Draw(canvas)
            for j,r in enumerate(sub):
                d.text((2,155*j),r['name']+'   Query | Positive | Hard negative',fill='black')
                for col,key in enumerate(('q','p','n')):
                    canvas.paste(images[r[key]].resize((264,133)),(288*col,155*j+18))
            canvas.save(OUT/f'{role}_sheet{k//4}.jpg',quality=90)
    s.write(OUT/'cases.json',rows)
    s.seal(OUT)
    s.verify(OUT)
    print(rows,flush=True)


if __name__=='__main__':
    main()
