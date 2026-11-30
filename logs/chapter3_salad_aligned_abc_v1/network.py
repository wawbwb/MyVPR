"""Five fresh aligned single-factor arms; sealed baseline imported read-only."""
from pathlib import Path
import importlib.util,math
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'logs/chapter3_salad_official_aligned_v1'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
aligned=module('sealed_aligned_base_5arm',BASE/'model.py')
old=module('sealed_ema768_definition',ROOT/'logs/chapter3_frozen_dino_salad_v1/model.py')
PHASE1=('arm_a_cbclf','arm_b_ema768_decoupled_x2','arm_c1_adaptive_dustbin')
PHASE2=('arm_c2_cproto','arm_b_ema768_decoupled_x1')
ARMS=PHASE1+PHASE2
def ratio(a,b):return a.float().flatten(1).norm(dim=1)/b.float().flatten(1).norm(dim=1).clamp_min(1e-12)
def offdiag(x):return x[:,~torch.eye(x.shape[-1],device=x.device,dtype=torch.bool)]
def cluster_stats(z):
    clusters=F.normalize(z.float()[:,256:].reshape(-1,128,64).transpose(1,2),dim=-1)
    gram=clusters@clusters.transpose(1,2);v=offdiag(gram)
    return dict(cluster_cosine=v.mean(1),cluster_squared=v.square().mean(1))
def prototype_loss(model):
    with torch.amp.autocast('cuda',enabled=False):
        w=F.normalize(model.salad.score[-1].weight.float().flatten(1),dim=1)
        gram=w@w.T;identity=torch.eye(len(w),device=w.device)
        return (gram-identity).square().sum()/64.
def prototype_diagnostics(model):
    with torch.no_grad():
        w=F.normalize(model.salad.score[-1].weight.float().flatten(1),dim=1);g=w@w.T
        mask=~torch.eye(64,dtype=torch.bool,device=w.device)
        return dict(offdiagonal_cosine_mean=float(g[mask].mean()),offdiagonal_cosine_squared_mean=float(g[mask].square().mean()),ortho_loss=float(prototype_loss(model)))

class CBCLF(nn.Module):
    def __init__(self):
        super().__init__();self.norm5=nn.LayerNorm(768);self.norm7=nn.LayerNorm(768)
        self.project=nn.Sequential(nn.Linear(1536,128),nn.GELU(),nn.Linear(128,768))
        self.gamma=nn.Parameter(torch.full((768,),.10))
    def forward(self,l5,l7,last):
        delta=self.project(torch.cat((self.norm5(l5),self.norm7(l7)),dim=-1));residual=self.gamma*delta
        return last+residual,residual
class DynamicDustbin(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_branch=nn.Sequential(nn.Linear(768,64),nn.GELU(),nn.Linear(64,1))
        self.local_branch=nn.Sequential(nn.Conv2d(768,64,1),nn.GELU(),nn.Conv2d(64,1,1))
        for head in (self.global_branch[-1],self.local_branch[-1]):nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    def forward(self,f,t,scalar):
        global_raw=self.global_branch(t);local_raw=self.local_branch(f).flatten(1)
        with torch.amp.autocast('cuda',enabled=False):return scalar.float()+2.*torch.tanh(global_raw.float()+local_raw.float())

class Experiment(aligned.AlignedBase):
    def __init__(self,out,arm):
        super().__init__(out);assert arm in ARMS+('base_aligned',);self.arm=arm;self.record=False
        cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
        try:
            cbclf=CBCLF();ema=nn.ModuleList([old.EMARes(),old.EMARes()]);dust=DynamicDustbin()
        finally:torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
        self.cbclf=cbclf if arm=='arm_a_cbclf' else None
        self.ema=ema if arm=='arm_b_ema768_decoupled_x2' else nn.ModuleList([ema[0]]) if arm=='arm_b_ema768_decoupled_x1' else None
        self.dynamic_dustbin=dust if arm=='arm_c1_adaptive_dustbin' else None
        if self.ema is not None and len(self.ema)==2:assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(self.ema[0].parameters(),self.ema[1].parameters()))
        self.train()
    @torch.no_grad()
    def prefix(self,images):
        x=self.dino.prepare_tokens_with_masks(images);l5=None
        for i,block in enumerate(self.dino.blocks[:8]):
            assert not block.training;x=block(x)
            if i==5 and self.cbclf is not None:
                cache_dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype
                l5=x[:,1:].detach().to(cache_dtype)
        # Preserve the original main-path boundary tensor exactly; auxiliary
        # frozen patch caches use BF16 during training and FP32 during FP32 eval.
        return (x.detach(),l5,x[:,1:].detach().to(cache_dtype)) if self.cbclf is not None else x.detach()
    def transport(self,scores,z):
        # Exactly upstream marginal/normalization arithmetic, with only the
        # dustbin row replaced by the requested per-image/per-location z.
        b,m,n=scores.shape
        with torch.amp.autocast('cuda',enabled=False):
            aug=torch.empty(b,m+1,n,device=scores.device,dtype=torch.float32)
            aug[:,:m,:]=scores.float();aug[:,m,:]=z.float()
            norm=-torch.tensor(math.log(n+m),device=scores.device)
            a=norm.expand(m+1).contiguous();bb=norm.expand(n).contiguous()
            a[-1]=a[-1]+math.log(n-m)
            return aligned.official.log_otp_solver(a.expand(b,-1),bb.expand(b,-1),aug,num_iters=3,reg=1.)-norm
    def tail(self,pack,grid):
        if self.cbclf is not None:tokens,l5,l7=pack
        else:tokens=pack;l5=l7=None
        x=tokens
        for block in self.dino.blocks[8:]:x=block(x)
        x=self.dino.norm(x);t=x[:,0];last=x[:,1:];stats={}
        if self.cbclf is not None:
            enhanced,residual=self.cbclf(l5,l7,last)
            if self.record:stats['a_residual_ratio']=ratio(residual.detach(),last)
        else:enhanced=last
        f=enhanced.transpose(1,2).reshape(len(x),768,*grid).contiguous()
        content=f
        if self.ema is not None:
            for i,block in enumerate(self.ema):
                before=content;content=block(before)
                if self.record:stats[f'b{i}_residual_ratio']=ratio((content-before).detach(),before)
        # No-routing-change arms use untouched upstream forward for training.
        if self.ema is None and self.dynamic_dustbin is None and not self.record:
            return self.salad((f,t)).float()
        agg=self.salad;features=agg.cluster_features(content).flatten(2)
        scores=agg.score(f).flatten(2);token=agg.token_features(t)
        if self.dynamic_dustbin is not None:
            z=self.dynamic_dustbin(f,t,agg.dust_bin);logp=self.transport(scores,z)
        else:
            logp=aligned.official.get_matching_probs(scores,agg.dust_bin,3)
            z=agg.dust_bin.float().expand(len(x),scores.shape[-1])
        probabilities=logp.exp()
        if self.record:
            stats.update(z_image_mean=z.mean(1).detach(),z_spatial_std=z.std(1,unbiased=False).detach(),
                z_square_mean=z.square().mean(1).detach(),dustbin_mean_probability=probabilities[:,-1,:].mean(1).detach(),
                dustbin_total_probability_mass=probabilities[:,-1,:].sum(1).detach())
            self.activity=stats
        probs=probabilities[:,:-1,:].unsqueeze(1).repeat(1,agg.cluster_dim,1,1)
        features=features.unsqueeze(2).repeat(1,1,agg.num_clusters,1)
        z=F.normalize(torch.cat((F.normalize(token,p=2,dim=-1),F.normalize((features*probs).sum(-1),p=2,dim=1).flatten(1)),-1),p=2,dim=-1)
        return z.float()
    def parameter_diagnostics(self):
        result=prototype_diagnostics(self);result['dust_bin']=float(self.salad.dust_bin.detach())
        if self.cbclf is not None:
            g=self.cbclf.gamma.detach();result['gamma']=dict(mean=float(g.mean()),std=float(g.std(unbiased=False)),max_abs=float(g.abs().max()))
        return result

def load_baseline(out):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);model=Experiment(out,'base_aligned').cuda()
    state=torch.load(BASE/'base_aligned/final.pt',map_location='cpu',weights_only=True)
    missing,unexpected=model.load_state_dict(state,strict=False);params=dict(model.named_parameters())
    assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
    return model.eval()
