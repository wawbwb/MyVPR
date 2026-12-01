"""Exact v2 hard partners,5-way CE and single-stage optimizer schedule."""
import math
import torch
from torch.nn import functional as F

def learning_rate(step,total_steps=2076):
 return 3e-4*step/100 if step<=100 else 1e-5+(3e-4-1e-5)*.5*(1+math.cos(math.pi*(step-100)/(total_steps-100)))

def make_optimizer(head):
 return torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],lr=3e-4,weight_decay=1e-4)

TRAINING_PROTOCOL=dict(seed=42,epochs=2,updates=2076,training_places=61514,places_per_batch_max=60,views=4,feature_chunk=60,anchor_chunk=60,grad_clip=1.,train_resolution=224,eval_resolution=322)

def mine(coarse,labels):
 s=coarse.float()@coarse.float().T;same=labels[:,None]==labels[None,:];eye=torch.eye(len(labels),device=labels.device,dtype=torch.bool)
 pos=s.masked_fill(~(same&~eye),torch.inf).argmin(1);city=labels//100000;neg=(~same)&(city[:,None]==city[None,:]);assert (neg.sum(1)>=4).all()
 return torch.cat((pos[:,None],s.masked_fill(~neg,-torch.inf).topk(4,dim=1).indices),1)
def chunk_loss(head,raw,w,partners,anchors,denominator,grid):
 e=head.embed(raw);q=e[anchors].repeat_interleave(5,0);r=e[partners[anchors].flatten()];qw=w[anchors].repeat_interleave(5,0);rw=w[partners[anchors].flatten()]
 scores=head.score(q,r,qw,rw,grid).reshape(len(anchors),5);loss=F.cross_entropy(head.log_alpha.exp().clamp(1.,50.)*scores,torch.zeros(len(anchors),device=raw.device,dtype=torch.long),reduction='sum')/denominator
 return loss,scores
