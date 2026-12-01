"""Pure local Stage2: exact v2 projection, matching and local-flow geometry."""
import math
import torch
from torch import nn
from torch.nn import functional as F
ARMS=('v2_r1_pca_res_mnn','v2_r2_pca_res_transport','v2_r3_pca_res_transport_geo')
def coords(grid,device):
 h,w=grid;y,x=torch.meshgrid((torch.arange(h,device=device,dtype=torch.float32)+.5)/h,(torch.arange(w,device=device,dtype=torch.float32)+.5)/w,indexing='ij');return torch.stack((x,y),-1).reshape(-1,2)
def distances(x):
 n=x.square().sum(-1);return (n.unsqueeze(-1)+n.unsqueeze(-2)-2*x@x.transpose(-1,-2)).clamp_min(0.)
class LocalFlow(nn.Module):
 kind='geo_local_flow'
 def __init__(self):
  super().__init__();self.log_sigma_pos=nn.Parameter(torch.tensor(math.log(.25)));self.log_sigma_disp=nn.Parameter(torch.tensor(math.log(.15)))
 def forward(self,m,c,grid):
  xy=coords(grid,m.device);delta=(m@xy)/(m.sum(-1,keepdim=True)+1e-6)-xy
  l=torch.exp(-distances(xy)/(2*self.log_sigma_pos.exp().clamp(.08,.60).square()));l=l*(1-torch.eye(len(xy),device=m.device))
  k=torch.exp(-distances(delta)/(2*self.log_sigma_disp.exp().clamp(.05,.50).square()))
  g=((l*k)@c.unsqueeze(-1)).squeeze(-1)/((l@c.unsqueeze(-1)).squeeze(-1)+1e-6)
  return (c*g).mean(-1)
 def constrain(self):
  self.log_sigma_pos.clamp_(math.log(.08),math.log(.60));self.log_sigma_disp.clamp_(math.log(.05),math.log(.50))
 def report(self):return dict(geometry=self.kind,sigma_pos=float(self.log_sigma_pos.detach().exp()),sigma_disp=float(self.log_sigma_disp.detach().exp()))
def geometry(kind):
 if kind is None:return None
 if kind!='geo_local_flow':raise ValueError('Only local-flow geometry is supported')
 return LocalFlow()

def foreground_prior(dustbin_probability):
 """Return raw foreground and the per-image mean-normalized matching prior."""
 foreground=(1.-dustbin_probability.float()).clamp_min(0.)
 return foreground,foreground/(foreground.mean(-1,keepdim=True)+1e-6)

@torch.inference_mode()
def rerank_top20(head,query_patches,candidate_patches,query_prior,candidate_prior,candidate_ids,grid):
 """One query [1,N,768], candidates [20,N,768]; return IDs and raw Stage2 scores."""
 if query_patches.shape[0]!=1 or candidate_patches.shape[0]!=20:raise ValueError('Expected one query and20candidates')
 e=head.embed(torch.cat((query_patches,candidate_patches),0))
 scores=head.score(e[:1].expand(20,-1,-1),e[1:],query_prior.expand(20,-1),candidate_prior,grid)
 order=torch.argsort(scores,descending=True,stable=True)
 return candidate_ids[order],scores,order

def match(q,r,wq,wr,tau,prior,geo,grid):
 s=q.float()@r.float().transpose(1,2);a=s/tau;m=a.softmax(-1)*a.softmax(-2);v=m*s.relu()
 if prior:v=v*torch.sqrt((wq.float().unsqueeze(2)*wr.float().unsqueeze(1)).clamp_min(0.))
 c=v.sum(-1)
 return c.mean(-1) if geo is None else geo(m,c,grid)
class RerankHead(nn.Module):
 def __init__(self,arm,pca,geo_kind=None):
  super().__init__();arm={'r1':ARMS[0],'r2':ARMS[1],'r3':ARMS[2]}.get(arm,arm);assert arm in ARMS;self.arm=arm;self.prior=arm!=ARMS[0];self.main=nn.Linear(768,128);self.res=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,256),nn.GELU(),nn.Linear(256,128))
  with torch.no_grad():self.main.weight.copy_(pca['components']);self.main.bias.copy_(-pca['components']@pca['mean']);nn.init.zeros_(self.res[-1].weight);nn.init.zeros_(self.res[-1].bias)
  self.log_tau=nn.Parameter(torch.tensor(math.log(.07)));self.log_alpha=nn.Parameter(torch.tensor(math.log(10.)));self.geometry=geometry(geo_kind) if arm==ARMS[2] else None
 def forward(self,x):
  return self.embed(x)
 def embed(self,x):
  x=F.normalize(x.float(),dim=-1);return F.normalize(self.main(x)+self.res(x),dim=-1)
 def score(self,q,r,wq,wr,grid,geo=None):return match(q,r,wq,wr,self.log_tau.exp().clamp(.02,.5),self.prior,self.geometry if geo is None else geo,grid)
 @torch.no_grad()
 def constrain(self):
  self.log_tau.clamp_(math.log(.02),math.log(.5));self.log_alpha.clamp_(0.,math.log(50.))
  if self.geometry is not None:self.geometry.constrain()
 def report(self):
  d=dict(tau_s=float(self.log_tau.detach().exp()),alpha=float(self.log_alpha.detach().exp()),parameters=sum(v.numel() for v in self.parameters()))
  if self.geometry is not None:d.update(self.geometry.report())
  return d
