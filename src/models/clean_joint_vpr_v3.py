"""V3 A-factor controls and standard dimension-scaled region allocation."""
import torch
from torch import nn
from torch.nn import functional as F
from src.models.clean_joint_vpr import CleanCRG, CleanDRA, CleanJointVPR
from src.models.light_abc_vpr import MLGA
from src.models.clean_joint_vpr_v2 import CleanRBRAv2


class CleanRBRAv3(CleanRBRAv2):
    def forward(self,last,raw):
        norm=last.norm(dim=1,keepdim=True)
        proposal=.20*norm*(last.shape[1]**-.5)*raw
        limit=(.025*norm).clamp_min(1e-12)
        base=proposal*torch.rsqrt(1+(proposal.norm(dim=1,keepdim=True)/limit).square())
        if self.score is None:return base,base
        tiles=F.adaptive_avg_pool2d(last.detach(),(6,6))
        tiles=F.normalize(tiles-tiles.mean((2,3),keepdim=True),dim=1)
        logits=self.score(tiles).tanh()*(32**-.5)
        weights=(logits.flatten(1).softmax(1)*36).reshape_as(logits)
        candidate=base*F.interpolate(weights,last.shape[-2:],mode="bilinear",align_corners=False)
        ref=base.flatten(1).square().sum(1)+1e-12
        energy=candidate.flatten(1).square().sum(1)+1e-12
        return candidate*(ref/energy).sqrt()[:,None,None,None],base


class MLGAThreeLayers(MLGA):
    def forward(self,layers):
        return super().forward(layers[-2],layers[-1])


class CleanJointVPRv3(CleanJointVPR):
    def __init__(self,agg,kind,a_kind):
        nn.Module.__init__(self)
        if a_kind not in ("mlga","crg") or kind not in ("a","ab","abc"):
            raise ValueError((kind,a_kind))
        self.a=CleanCRG() if a_kind=="crg" else MLGAThreeLayers()
        self.b=CleanRBRAv3(kind!="a")
        self.c=CleanDRA(agg.boqs,"shared") if kind=="abc" else None