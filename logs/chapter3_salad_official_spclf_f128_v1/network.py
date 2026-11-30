"""Two independent matched SALAD experiments; no old neck or orthogonal loss."""
from pathlib import Path
import importlib.util
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'logs/chapter3_salad_official_base'
HISTORY=ROOT/'logs/chapter3_salad_official_bc_v1'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
original=module('read_only_ft4_salad_base',BASE/'model.py')
from src.models.aggregators.salad import log_optimal_transport
def relative(delta,x):return delta.float().flatten(1).norm(dim=1)/x.float().flatten(1).norm(dim=1).clamp_min(1e-12)
def cluster_gram(z):
    f=F.normalize(z.float()[:,256:].reshape(-1,128,64).transpose(1,2),dim=-1)
    return f@f.transpose(1,2)
def offdiag(gram):return gram[:,~torch.eye(64,device=gram.device,dtype=torch.bool)]

class SPCLF(nn.Module):
    def __init__(self):
        super().__init__();self.norm8=nn.LayerNorm(768);self.norm10=nn.LayerNorm(768)
        self.layer_logits=nn.Parameter(torch.tensor([-2.2,-2.2,0.]).unsqueeze(1).expand(3,768).clone())
        self.record=False
    def forward(self,u8,u10,u11):
        layers=(self.norm8(u8),self.norm10(u10),u11);w=self.layer_logits.softmax(dim=0)
        parts=[w[i][None,None,:]*x for i,x in enumerate(layers)]
        low=parts[0]+parts[1];fused=low+parts[2]
        if self.record:
            self.activity=relative(low.detach(),fused)
            self.diagnostics=dict(nonlast_to_fused=self.activity,nonlast_to_last=relative(low.detach(),parts[2]),
                block8_to_fused=relative(parts[0].detach(),fused),block10_to_fused=relative(parts[1].detach(),fused),
                fused_change_from_last=relative((fused-u11).detach(),u11))
        return fused

class EMARes(nn.Module):
    def __init__(self,channels=128,groups=16,rho=.15):
        super().__init__();assert channels%groups==0
        self.groups,self.rho=groups,rho;cg=channels//groups
        self.axis=nn.Conv2d(cg,cg,1);self.norm=nn.GroupNorm(1,cg)
        self.local=nn.Conv2d(cg,cg,3,padding=1,groups=cg,bias=False)
        self.up=nn.Conv2d(channels,channels,1,bias=False);nn.init.zeros_(self.up.weight);self.record=False
    def forward(self,x):
        b,c,h,w=x.shape;grouped=x.reshape(b*self.groups,c//self.groups,h,w)
        gh=self.axis(grouped.mean(3,keepdim=True)).sigmoid();gw=self.axis(grouped.mean(2,keepdim=True)).sigmoid()
        b1=self.norm(grouped*gh*gw);b2=F.gelu(self.local(grouped))
        raw=self.up((b1+b2).reshape(b,c,h,w))
        delta=self.rho*x.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),x)
        return x+delta

class SaladExperiment(original.SaladBase):
    def __init__(self,out,arm):
        super().__init__(out);assert arm in ('salad_base','arm_a_spclf','arm_b_f128');self.arm=arm
        cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
        try:
            spclf=SPCLF();f128=nn.ModuleList([EMARes(),EMARes()])
        finally:torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
        self.spclf=spclf if arm=='arm_a_spclf' else None
        self.f128=f128 if arm=='arm_b_f128' else None
        if self.f128 is not None:assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(self.f128[0].parameters(),self.f128[1].parameters()))
        self.train()
    def tail(self,tokens,grid):
        x=tokens;layers={}
        for i,block in enumerate(self.dino.blocks[8:],8):
            x=block(x)
            if self.spclf is not None and i in (8,10):layers[i]=x[:,1:]
        x=self.dino.norm(x);patches=x[:,1:];cls=x[:,0]
        if self.spclf is not None:patches=self.spclf(layers[8],layers[10],patches)
        spatial=patches.transpose(1,2).reshape(len(x),768,*grid).contiguous()
        if self.f128 is None:return F.normalize(self.salad((spatial,cls)).float(),dim=1)
        # Original score and token branches read untouched 768-d features.
        agg=self.salad;f=agg.cluster_features(spatial)
        for block in self.f128:f=block(f)
        f=f.flatten(2);p=agg.score(spatial).flatten(2);t=agg.token_features(cls)
        p=log_optimal_transport(p,agg.dust_bin,3).exp()[:,:-1,:]
        p=p.unsqueeze(1).repeat(1,agg.cluster_dim,1,1)
        f=f.unsqueeze(2).repeat(1,1,agg.num_clusters,1)
        local=F.normalize((f*p).sum(-1),p=2,dim=1).flatten(1)
        z=F.normalize(torch.cat((F.normalize(t,p=2,dim=-1),local),-1),p=2,dim=-1)
        return F.normalize(z.float(),dim=1)

def load_history(out,arm):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    if arm=='salad_base':model=SaladExperiment(out,arm).cuda();path=BASE/'salad_base/final.pt'
    else:
        assert arm=='arm_b'
        old=module('read_only_bc_history',HISTORY/'network.py');model=old.SaladAblation(out,'arm_b').cuda();path=HISTORY/'arm_b/final.pt'
    missing,unexpected=model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=False)
    params=dict(model.named_parameters());assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
    return model.eval()
