"""Frozen BoQ discount for spatially nonlocal, repeated patch features."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_spatial_relation as anchor
from scripts import chapter3_c_database_graph as graph
s = anchor.shared
OUT = Path('logs/chapter3_c_patch_burst_audit_v1')


def encode(agg,f):
    z = agg.proj_c(s.context.native_feature_layout(f.contiguous()))
    h,w = z.shape[-2:]
    tokens = agg.norm_input(z.flatten(2).transpose(1,2))
    u = F.normalize(tokens,dim=-1)
    sim = u @ u.transpose(1,2)
    loc = torch.arange(h*w,device='cuda')
    near = ((loc[:,None]//w-loc//w).abs()<=2)&((loc[:,None]%w-loc%w).abs()<=2)
    density = sim.masked_fill(near,-torch.inf).topk(8).values.mean(-1)
    bias = -.25*((density-density.mean(1,keepdim=True))/density.std(1,keepdim=True).clamp_min(1e-8)).clamp(-3,3)
    x,first,_ = agg.boqs[0](tokens)
    last = agg.boqs[1]
    x = last.encoder(x)
    q = last.queries.repeat(len(x),1,1)
    q = last.norm_q(q+last.self_attn(q,q,q)[0])
    outputs = {}
    for name,b in [('base',None),('discount',bias)]:
        mask = None if b is None else b[:,None,None].expand(-1,last.cross_attn.num_heads,q.shape[1],-1).reshape(-1,q.shape[1],h*w)
        out,att = last.cross_attn(q,x,x,attn_mask=mask,average_attn_weights=False)
        outputs[name+"_attention"] = att.mean((1,2))
        joined = torch.cat((first,last.norm_out(out)),1)
        outputs[name] = F.normalize(agg.fc(joined.transpose(1,2)).flatten(1))
    return outputs,u,density,(h,w)


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model = s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    ds = [ds for ds in s.retrieval.benchmark_datasets(322) if ds.dataset_name=='pitts30k-val'][0]
    tag = ds.dataset_name+'_322'
    prev = np.load(Path('logs/chapter3_c_patch_burst_v1')/(tag+'.npz'))
    rows = np.flatnonzero(prev['base'][:,0]!=prev['discount'][:,0])
    gallery = ds.num_references
    needed = np.r_[np.arange(gallery),gallery+rows]
    banks = {k:np.empty((len(needed),12288),np.float32) for k in ('base','discount')}
    for i,(images,ids) in enumerate(DataLoader(Subset(ds,needed.tolist()),batch_size=4,num_workers=4)):
        values,_,_,_ = encode(model.visual.aggregator,anchor.enhanced(model,images.cuda()))
        for k,bank in banks.items():
            bank[i*4:i*4+len(ids)] = values[k].cpu().numpy()
    top = {}
    for k,v in banks.items():
        top[k] = (torch.from_numpy(v[gallery:]).cuda() @ torch.from_numpy(v[:gallery]).cuda().T).argmax(1).tolist()
    detail = {}
    allids = sorted(set((gallery+rows).tolist()+top['base']+top['discount']))
    for images,ids in DataLoader(Subset(ds,allids),batch_size=4):
        out,tokens,density,hw = encode(model.visual.aggregator,anchor.enhanced(model,images.cuda()))
        for j,id in enumerate(ids.tolist()):
            cut = density[j].topk(len(density[j])//5).indices
            change = out['base_attention'][j]-out['discount_attention'][j]
            drop = change.topk(len(change)//5).indices
            im = images[j]*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None]
            img = Image.fromarray((im.permute(1,2,0).clamp(0,1).numpy()*255).astype('uint8')).resize((120,120))
            overlay = img.copy()
            pen = ImageDraw.Draw(overlay)
            for index in drop.tolist():
                y,x = divmod(index,hw[1])
                pen.rectangle((120*x//hw[1],120*y//hw[0],120*(x+1)//hw[1]-1,120*(y+1)//hw[0]-1),outline=(255,50,30))
            detail[id] = (img,overlay,tokens[j].cpu(),cut.cpu(),float(change[cut].sum()))
    record = []
    for j,row in enumerate(rows.tolist()):
        fixed = bool(prev['discount'][row,0])
        p,n = (top['discount'][j],top['base'][j]) if fixed else (top['base'][j],top['discount'][j])
        assert p in ds.ground_truth[row] and n not in ds.ground_truth[row]
        a,b = [torch.from_numpy(v[[gallery+j,p,n]]).cuda() for v in banks.values()]
        # Split the bilinear change equally across the two possible intervention orders.
        qterm = (b[0]-a[0]) @ ((a[1]-a[2]+b[1]-b[2])/2)
        pterm = ((a[0]+b[0])/2) @ (b[1]-a[1])
        nterm = -((a[0]+b[0])/2) @ (b[2]-a[2])
        before = a[0]@(a[1]-a[2])
        after = b[0]@(b[1]-b[2])
        assert abs(float(after-before-qterm-pterm-nterm))<2e-6 and bool(after>0)==fixed and bool(before<0)==fixed
        qi = gallery+row
        qt,cut = detail[qi][2:4]
        local = [(qt[cut].cuda()@detail[id][2].cuda().T).amax(1).mean().item() for id in (p,n)]
        record.append(dict(query=row,positive=p,rival=n,fixed=fixed,margin=[float(before),float(after)],effects=[float(qterm),float(pterm),float(nterm)],local_pos_minus_neg=local[0]-local[1],attention_removed=[detail[id][4] for id in (qi,p,n)]))
    for label in ('fixed','lost'):
        group = [r for r in record if r['fixed']==(label=='fixed')]
        for start in range(0,len(group),8):
            subset = group[start:start+8]
            sheet = Image.new('RGB',(744,25+len(subset)*142),'white')
            pen = ImageDraw.Draw(sheet)
            for i,title in enumerate(('Query','Positive','Wrong place')):
                pen.text((i*248+6,5),title,fill='black')
            for i,r in enumerate(subset):
                y = 25+i*142
                for col,id in enumerate((gallery+r['query'],r['positive'],r['rival'])):
                    for k in range(2):
                        sheet.paste(detail[id][k],(col*248+120*k,y))
                pen.text((4,y+121),'Query '+str(r['query'])+' | '+label,fill='black')
            sheet.save(OUT/f'{label}_{start//8+1}.jpg',quality=91)
    summary = {}
    for label in ('fixed','lost'):
        group = [r for r in record if r['fixed']==(label=='fixed')]
        eff = np.array([r['effects'] for r in group])
        summary[label] = dict(n=len(group),dominant=np.bincount(abs(eff).argmax(1),minlength=3).tolist(),mean_effect=eff.mean(0).tolist(),
             repeated_closer_to_wrong=sum(r['local_pos_minus_neg']<0 for r in group),attention_removed=np.mean([r['attention_removed'] for r in group],axis=0).tolist())
    s.write(OUT/'cases.json',record)
    s.write(OUT/'summary.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    main()
