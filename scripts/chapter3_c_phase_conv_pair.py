"""Paired zero-init BoQ log-attention convolution with translation consistency."""
import copy
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_patch_phase_query as phase
from scripts import chapter3_c_depth_residual_factorial as d
s=phase.s
OUT=Path('logs/chapter3_c_phase_conv_pair_v1')


def shift(x,dx):
    return F.pad(x,(7,7,0,0),mode='reflect')[:,:,:,7+dx:7+dx+x.shape[-1]].contiguous()


@torch.no_grad()
def extract(model,images):
    agg=model.visual.aggregator
    z=agg.proj_c(s.context.native_feature_layout(phase.anchor.enhanced(model,images)))
    h,w=z.shape[-2:]
    x=agg.norm_input(z.flatten(2).transpose(1,2))
    results=[]
    for layer in agg.boqs:
        x=layer.encoder(x)
        q=layer.queries.repeat(len(x),1,1)
        q=layer.norm_q(q+layer.self_attn(q,q,q)[0])
        mha=layer.cross_attn
        _,att=mha(q,x,x,average_attn_weights=False)
        v=F.linear(x,mha.in_proj_weight.chunk(3)[2],mha.in_proj_bias.chunk(3)[2])
        v=v.reshape(len(x),h*w,mha.num_heads,-1).transpose(1,2)
        results.append((att,v,h,w))
    return results


def read(agg,head,data):
    parts,maps=[],[]
    for conv,layer,(a,v,h,w) in zip(head,agg.boqs,data):
        b,nh,slots,cells=a.shape
        log=a.clamp_min(1e-12).log()
        feature=(log-log.mean(-1,keepdim=True)).reshape(b*nh,slots,h,w)
        change=.5*conv(feature).reshape_as(a).tanh()
        weight=(log+change).softmax(-1)
        attended=(weight@v).transpose(1,2).reshape(b,slots,-1)
        parts.append(layer.norm_out(layer.cross_attn.out_proj(attended)))
        maps.append(weight.reshape(b,nh,slots,h,w))
    return F.normalize(agg.fc(torch.cat(parts,1).transpose(1,2)).flatten(1)),maps


def consistency(maps,dx):
    losses=[]
    for m in maps:
        a,b=m.chunk(2)
        def align(x,right):
            neighbor=x[...,2:] if right else x[...,:-2]
            val=(.75*x[...,1:-1]+.25*neighbor).flatten(-2)
            return val/val.sum(-1,keepdim=True)
        a,b=align(a,dx>0),align(b,dx<0)
        losses.append((a.sqrt()-b.sqrt()).square().sum(-1).mean())
    return sum(losses)/len(losses)


def fit(model,heads):
    args=s.rules.settings(True)
    path=d.prev.prior.metric.OUT/'training_bank.pt'
    assert s.sha(path)==s.read(d.OUT/'contract.json')['bank']
    bank=torch.load(path,mmap=True,weights_only=True)
    groups=torch.unique(torch.cat(bank['batches'][:64])//4)
    groups=groups[np.random.default_rng(42).permutation(len(groups))[:256]]
    refs=bank['values'][groups*4+3].cuda()
    labels={int(row)//4:label for batch,ids in zip(s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule'],bank['batches']) for row,label in zip(ids[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
    trace=[]
    for i,(images,_,meta) in enumerate(d.loader(groups,ds,labels)):
        place=int(groups[i])
        torch.testing.assert_close(meta['coordinates'][0],bank['coords'][place*4:place*4+4],rtol=0,atol=0)
        x=images[0,:3].cuda()
        dx=7 if i%2==0 else -7
        data=extract(model,torch.cat((x,shift(x,dx))))
        opt.zero_grad(set_to_none=True)
        row={}
        for k,head in heads.items():
            desc,maps=read(model.visual.aggregator,head,data)
            if i==0:
                torch.testing.assert_close(desc[:3].detach().cpu(),bank['values'][place*4:place*4+3],rtol=.001,atol=.00003)
            retrieval=F.cross_entropy((desc@refs.T)/.05,torch.full((len(desc),),i,device='cuda',dtype=torch.long))
            equiv=consistency(maps,dx)
            loss=retrieval+(equiv if k=='consistent' else 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            row[k]=[float(retrieval.detach()),float(equiv.detach())]
        opt.step()
        trace.append(row)
        if (i+1)%64==0:
            print('step',i+1,row,flush=True)
    s.readout.atomic_save(OUT/'heads.pt',heads.state_dict())
    s.write(OUT/'training.json',trace)


@torch.inference_mode()
def evaluate(model,heads):
    summary={}
    for ds,(tag,base,q,g,truth,archive,_) in zip(s.retrieval.benchmark_datasets(322),phase.graph.public_banks()):
        old=np.load(phase.OUT/f'{tag}.npz')
        chosen=old['queries']
        allhits={}
        banks={k:np.empty_like(base) for k in heads}
        agg=model.visual.aggregator
        for imgs,ids in DataLoader(ds,batch_size=4,num_workers=4):
            data=extract(model,imgs.cuda())
            for k,head in heads.items():
                banks[k][ids.numpy()]=read(agg,head,data)[0].cpu().numpy()
        def hits(scores,indices):
            top=scores.topk(10).indices.cpu().numpy()
            return [[np.isin(row[:k],truth[j]).any() for k in (1,10)] for row,j in zip(top,indices)]
        for k,v in [('base',base),*banks.items()]:
            refs=torch.from_numpy(v[g]).cuda()
            clean=[]
            for start in range(0,len(q),32):
                ids=np.arange(start,min(start+32,len(q)))
                clean.extend(hits(torch.from_numpy(v[q[ids]]).cuda()@refs.T,ids))
            allhits[k]=np.array(clean)
            del refs
        np.testing.assert_array_equal(allhits['base'][:,0],archive)
        for k in heads:
            # One reference bank at a time to respect the GPU cap.
            refs=torch.from_numpy(banks[k][g]).cuda()
            for dx in (-7,7):
                result=[]
                stability=[]
                for i,(imgs,_) in enumerate(DataLoader(Subset(ds,q[chosen].tolist()),batch_size=4,num_workers=4)):
                    x=imgs.cuda()
                    clean=extract(model,x)
                    displaced=extract(model,shift(x,dx))
                    v,m=read(agg,heads[k],displaced)
                    _,orig=read(agg,heads[k],clean)
                    stability.extend([float(consistency([torch.cat((a[j:j+1],b[j:j+1])) for a,b in zip(orig,m)],dx)) for j in range(len(x))])
                    result.extend(hits(v@refs.T,chosen[i*4:i*4+len(x)]))
                allhits[k+str(dx)]=np.array(result)
                allhits[k+'_alignment'+str(dx)]=np.array(stability)
            del refs
        row={}
        for k in ('base',*heads):
            v=allhits[k]
            entry=dict(correct=v.sum(0).tolist(),fixed=(v&~allhits['base']).sum(0).tolist(),lost=(~v&allhits['base']).sum(0).tolist())
            orig=v[chosen,0]
            shifts=[old[str(dx)][:,0] if k=='base' else allhits[k+str(dx)][:,0] for dx in (-7,7)]
            entry['shift_correct']=[int(a.sum()) for a in shifts]
            entry['shift_losses']=[int((orig&~a).sum()) for a in shifts]
            if k!='base':
                entry['alignment']=float(np.mean([allhits[k+'_alignment'+str(dx)].mean() for dx in (-7,7)]))
            row[k]=entry
        summary[tag]=row
        np.savez_compressed(OUT/f'{tag}.npz',chosen=chosen,**allhits)
        s.write(OUT/'summary.json',summary)
        print(tag,row,flush=True)
        del banks,base,v


def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2800*1024**2
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval().requires_grad_(False)
    layers=nn.ModuleList()
    for block in model.visual.aggregator.boqs:
        n=block.queries.shape[1]
        conv=nn.Conv2d(n,n,3,padding=1,padding_mode='replicate',groups=n,bias=False)
        nn.init.zeros_(conv.weight)
        layers.append(conv)
    heads=nn.ModuleDict({k:copy.deepcopy(layers) for k in ('plain','consistent')}).cuda()
    if not (OUT/'heads.pt').exists():
        fit(model,heads)
    else:
        heads.load_state_dict(torch.load(OUT/'heads.pt',weights_only=True))
    evaluate(model,heads.eval())

if __name__=='__main__':
    main()
