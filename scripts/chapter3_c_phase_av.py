"""Two-factor aligned BoQ attention/value swap on half-patch translations."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_phase_stage_pairs as prior
phase,s=prior.phase,prior.s
OUT=Path('logs/chapter3_c_phase_av_v1')


def mix(model,images,dx):
    agg=model.visual.aggregator
    features=phase.anchor.enhanced(model,images)
    z=agg.proj_c(s.context.native_feature_layout(features.contiguous()))
    h,w=z.shape[-2:]
    assert w*14==images.shape[-1]
    x=agg.norm_input(z.flatten(2).transpose(1,2))
    bags=[[] for _ in range(6)]
    for layer in agg.boqs:
        x=layer.encoder(x)
        q=layer.queries.repeat(len(x),1,1)
        q=layer.norm_q(q+layer.self_attn(q,q,q)[0])
        att=layer.cross_attn
        _,a=att(q,x,x,average_attn_weights=False)
        b,heads,slots,cells=a.shape
        v=F.linear(x,att.in_proj_weight.chunk(3)[2],att.in_proj_bias.chunk(3)[2])
        v=v.view(b,cells,heads,-1).transpose(1,2)
        def combine(alpha,val):
            y=(alpha@val).transpose(1,2).reshape(1,slots,-1)
            return layer.norm_out(att.out_proj(y))
        for j in range(2):
            bags[j].append(combine(a[j:j+1],v[j:j+1]))
        def align(y,j):
            y=y.reshape(*y.shape[:-1],h,w)
            # A shared intermediate lattice: each input is resampled by a quarter patch.
            right=(dx>0)==(j==0)
            neighbor=y[...,2:] if right else y[...,:-2]
            return (.75*y[...,1:-1]+.25*neighbor).flatten(-2)
        aa=[align(a[j:j+1],j) for j in range(2)]
        aa=[t/t.sum(-1,keepdim=True) for t in aa]
        vv=[align(v[j:j+1].transpose(-1,-2),j).transpose(-1,-2) for j in range(2)]
        for k,(i,j) in enumerate(((0,0),(1,0),(0,1),(1,1)),2):
            bags[k].append(combine(aa[i],vv[j]))
    outputs=torch.cat([F.normalize(agg.fc(torch.cat(parts,1).transpose(1,2)).flatten(1)) for parts in bags])
    torch.testing.assert_close(outputs[:2],model.readout(features),atol=.00003,rtol=.001)
    return outputs


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    summary={}
    for ds,(tag,base,q,g,truth,archive,_) in zip(s.retrieval.benchmark_datasets(322),phase.graph.public_banks()):
        flips=s.read(prior.OUT/f'{tag}.json')
        chosen=np.load(phase.OUT/f'{tag}.npz')['queries']
        refs=torch.from_numpy(base[g]).cuda()
        jobs=[(r['query'],r['dx'],'lost' if r['lost'] else 'fixed',r['positive'],r['negative']) for r in flips]
        rng=np.random.default_rng(20261122)
        for j in rng.choice(chosen,256,replace=False):
            score=torch.from_numpy(base[q[j]]).cuda()@refs.T
            gt=torch.as_tensor(truth[j],device='cuda',dtype=torch.long)
            p=int(gt[score[gt].argmax()])
            score[gt]=-torch.inf
            jobs.append((int(j),int(rng.choice([-7,7])),'random',p,int(score.argmax())))
        rows=[]
        for j,dx,group,p,n in jobs:
            img=ds[int(q[j])][0][None].cuda()
            pad=F.pad(img,(7,7,0,0),mode='reflect')
            shifted=pad[:,:,:,7+dx:7+dx+img.shape[-1]]
            out=mix(model,torch.cat((img,shifted)),dx)
            gap=(out@(refs[p]-refs[n])).cpu().numpy()
            if group!='random':
                assert (gap[0]>0)==(group=='lost') and (gap[1]>0)==(group=='fixed')
            rows.append(dict(query=j,dx=dx,group=group,positive=p,negative=n,margins=gap.tolist()))
        summary[tag]={}
        for group in ('random','lost','fixed'):
            a=np.array([r['margins'] for r in rows if r['group']==group])
            full0,full1,m00,m10,m01,m11=a.T
            at=.5*((m10-m00)+(m11-m01))
            va=.5*((m01-m00)+(m11-m10))
            np.testing.assert_allclose(at+va,m11-m00,atol=1e-7)
            summary[tag][group]=dict(n=len(a),attention_abs=float(abs(at).mean()),value_abs=float(abs(va).mean()),attention_signed=float(at.mean()),value_signed=float(va.mean()),value_larger=int((abs(va)>abs(at)).sum()),native_delta=float((full1-full0).mean()),aligned_delta=float((m11-m00).mean()),same_flip=int((((m00>0)==(full0>0))&((m11>0)==(full1>0))&((full1>0)!=(full0>0))).sum()))
        s.write(OUT/f'{tag}.json',rows)
        s.write(OUT/'summary.json',summary)
        print(tag,summary[tag],flush=True)

if __name__=='__main__':
    main()
