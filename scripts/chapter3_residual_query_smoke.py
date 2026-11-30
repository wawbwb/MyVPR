"""Integration check on four training places, including zero-init parity and gradients."""
import os
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_depth_residual_factorial as d
from src.models.chapter3_residual_query_assignment import ABWithResidualQueries


def main():
    os.chdir(ROOT)
    s=d.s
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.09)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42)
    args=s.rules.settings(True)
    ab=s.intervention.build(args,torch.device('cuda')).eval()
    model=ABWithResidualQueries(ab).cuda().train()
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',mmap=True,weights_only=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ids in zip(schedule,bank['batches']) for r,l in zip(ids[::4],batch)}
    places=torch.unique(bank['batches'][0]//4)[:4]
    assert len(places)==4
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    batches=[images[0,:2].cuda() for images,_,_ in d.loader(places,ds,labels)]
    opt=torch.optim.AdamW(model.c.parameters(),lr=.001)
    stats={}
    for step in range(2):
        desc=[]
        for p,images in zip(places,batches):
            v,plan,features=model(images,diagnostics=True)
            desc.append(v)
            if step==0:
                expected=bank['values'][int(p)*4:int(p)*4+2]
                torch.testing.assert_close(v.detach().cpu(),expected,rtol=.001,atol=3e-5)
                with torch.no_grad():
                    actual=ab.readout(features)
                torch.testing.assert_close(v,actual,rtol=.001,atol=3e-5)
                stats['parity_max']=max(stats.get('parity_max',0),float((v-actual).abs().max().detach()))
                row=plan.sum(-1)
                row_error=float((row[:,:-1]-1).abs().max().detach())
                col_error=float((plan.sum(1)-1).abs().max().detach())
                assert max(row_error,col_error)<.001
                stats.update(slots=model.c.slots,cells=plan.size(-1),row_error_max=max(stats.get('row_error_max',0),row_error),patch_error_max=max(stats.get('patch_error_max',0),col_error))
        pairs=torch.stack(desc)
        scores=pairs[:,0]@pairs[:,1].T/.05
        loss=F.cross_entropy(scores,torch.arange(len(batches),device='cuda'))
        opt.zero_grad()
        loss.backward()
        for name,layer in [('expand',model.c.expand),('score',model.c.scores[-1]),('values',model.c.values)]:
            norm=float(layer.weight.grad.norm())
            assert torch.isfinite(layer.weight.grad).all()
            if step==1 or name=='expand':
                assert norm>0
            stats[f'{name}_grad_{step}']=norm
        assert all(p.grad is None for p in ab.parameters())
        opt.step()
    stats['trainable']=sum(p.numel() for p in model.parameters() if p.requires_grad)
    folder=Path('logs/chapter3_residual_query_smoke_v1')
    folder.mkdir(exist_ok=True,parents=True)
    s.write(folder/'summary.json',stats)
    print(stats,flush=True)


if __name__=='__main__':
    main()
