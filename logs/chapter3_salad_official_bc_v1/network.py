"""Exact FT4 SALAD base plus sealed full1.23M CCF and two independent EMA blocks."""
from pathlib import Path
import importlib.util
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'logs/chapter3_salad_official_base'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

original=module('sealed_salad_base_network',BASE/'model.py')
previous=module('sealed_frozen_salad_v1_network',ROOT/'logs/chapter3_frozen_dino_salad_v1/model.py')
from src.models.clean_joint_vpr import CleanCRG
from src.models.aggregators.salad import log_optimal_transport

def relative(delta,x):return delta.float().flatten(1).norm(dim=1)/x.float().flatten(1).norm(dim=1).clamp_min(1e-12)

class AnchoredCCF(CleanCRG):
    def __init__(self):super().__init__();self.record=False
    def forward(self,layers):
        raw=super().forward(layers);last=layers[-1]
        delta=.05*last.float().square().mean(1,keepdim=True).sqrt().detach()*raw.tanh()
        if self.record:self.activity=relative(delta.detach(),last)
        return last+delta

def cluster_gram(z):
    f=F.normalize(z.float()[:,256:].reshape(-1,128,64).transpose(1,2),dim=-1)
    return f@f.transpose(1,2)

def offdiag(gram):return gram[:,~torch.eye(64,device=gram.device,dtype=torch.bool)]

class SaladAblation(original.SaladBase):
    def __init__(self,out,arm):
        super().__init__(out)
        assert arm in ('salad_base','arm_a','arm_ab','arm_abc','arm_b','arm_bc_margin')
        self.arm=arm
        # Additional module initialization must not advance the baseline's training RNG stream.
        cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
        try:
            a=AnchoredCCF();b=nn.ModuleList([previous.EMARes(),previous.EMARes()])
        finally:
            torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
        self.a=a if arm in ('arm_a','arm_ab','arm_abc') else None
        self.b=b if arm in ('arm_ab','arm_abc','arm_b','arm_bc_margin') else None
        if self.a is not None:assert sum(p.numel() for p in self.a.parameters())==1229698
        if self.b is not None:
            assert sum(p.numel() for p in self.b.parameters())==1181376
            assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(self.b[0].parameters(),self.b[1].parameters()))
        self.train()

    def tail(self,tokens,grid,return_aux=False):
        l8=tokens[:,1:].transpose(1,2).reshape(len(tokens),768,*grid)
        x=tokens;l10=None
        for i,block in enumerate(self.dino.blocks[8:],8):
            x=block(x)
            if i==9:l10=x[:,1:].transpose(1,2).reshape(len(x),768,*grid)
        x=self.dino.norm(x)
        last=x[:,1:].transpose(1,2).reshape(len(x),768,*grid).contiguous();cls=x[:,0]
        return self.readout((l8,l10,last,cls),return_aux=return_aux)

    def features(self,tokens,grid):
        l8=tokens[:,1:].transpose(1,2).reshape(len(tokens),768,*grid)
        x=tokens;l10=None
        for i,block in enumerate(self.dino.blocks[8:],8):
            x=block(x)
            if i==9:l10=x[:,1:].transpose(1,2).reshape(len(x),768,*grid)
        x=self.dino.norm(x)
        return l8,l10,x[:,1:].transpose(1,2).reshape(len(x),768,*grid).contiguous(),x[:,0]

    def readout(self,features,disable_a=False,return_aux=False):
        l8,l10,last,cls=features
        spatial=self.a((l8,l10,last)) if self.a is not None and not disable_a else last
        if self.b is not None:
            for block in self.b:spatial=block(spatial)
        if not return_aux:return F.normalize(self.salad((spatial,cls)).float(),dim=1)
        # Operation order/layout identical to repository SALAD; expose pre-concat unit clusters.
        agg=self.salad;f=agg.cluster_features(spatial).flatten(2);p=agg.score(spatial).flatten(2);t=agg.token_features(cls)
        p=log_optimal_transport(p,agg.dust_bin,3).exp()[:,:-1,:]
        p=p.unsqueeze(1).repeat(1,agg.cluster_dim,1,1)
        f=f.unsqueeze(2).repeat(1,1,agg.num_clusters,1)
        fhat=F.normalize((f*p).sum(-1),p=2,dim=1)
        z=F.normalize(torch.cat((F.normalize(t,p=2,dim=-1),fhat.flatten(1)),-1),p=2,dim=-1)
        z=F.normalize(z.float(),dim=1)
        with torch.amp.autocast('cuda',enabled=False):
            clusters=fhat.float().transpose(1,2)
            penalty=F.relu(offdiag(clusters@clusters.transpose(1,2)).abs()-.15).square().mean(1)
        return z,penalty

def load_trained_baseline(out):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    value=SaladAblation(out,'salad_base').cuda()
    state=torch.load(BASE/'salad_base/final.pt',map_location='cpu',weights_only=True)
    missing,unexpected=value.load_state_dict(state,strict=False)
    params=dict(value.named_parameters())
    assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
    return value.eval()
