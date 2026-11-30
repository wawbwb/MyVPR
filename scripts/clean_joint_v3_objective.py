"""V2 relational KL control and unilateral margin preservation."""
import torch
from torch.nn import functional as F
from scripts.clean_joint_v2_mining import ObjectiveV2


class ObjectiveV3(ObjectiveV2):
    def __init__(self,mode):
        super().__init__()
        assert mode in ("kl_v2","oneway")
        self.mode=mode

    def branch(self,z,ref,labels,positive,negative,anchor_weight):
        if self.mode=="kl_v2":
            return super().branch(z,ref,labels,positive,negative,anchor_weight)
        # Reuse the exact GPS-valid MS implementation. Its KD and anchor
        # diagnostics are computed but are absent from this objective.

        # Recompute MS alone, avoiding subtraction/cancellation of KL.
        with torch.no_grad():
            s=self.miner.distance(z,z)
            max_neg=s.masked_fill(~negative,-torch.inf).amax(1,keepdim=True)
            min_pos=s.masked_fill(~positive,torch.inf).amin(1,keepdim=True)
            pairs=(*torch.where(positive & (s-self.miner.epsilon<max_neg)),
                   *torch.where(negative & (s+self.miner.epsilon>min_pos)))
        ms=self.ms(z,labels,pairs)
        valid=positive.any(1)&negative.any(1)
        s=z@z.T
        positive_max=s.masked_fill(~positive,-torch.inf).amax(1)
        negative_max=s.masked_fill(~negative,-torch.inf).amax(1)
        hardest=negative_max-s.masked_fill(~positive,torch.inf).amin(1)
        margin=positive_max-negative_max
        with torch.no_grad():
            target=ref.detach()@ref.detach().T
            target_margin=target.masked_fill(~positive,-torch.inf).amax(1)-target.masked_fill(~negative,-torch.inf).amax(1)
        hard=F.softplus(hardest[valid]/.05).mean() if valid.any() else z.sum()*0.
        keep_mask=valid&(target_margin>0)
        keep=F.relu(target_margin-margin)[keep_mask].mean() if keep_mask.any() else z.sum()*0.
        anchor=(1-(z*ref.detach()).sum(-1)).mean()
        return ms+.15*hard+.20*keep+anchor_weight*anchor,dict(ms=ms.item(),hard=hard.item(),keep=keep.item(),anchor=anchor.item())

    def __call__(self,output,ref,labels,pos,neg):
        if self.mode=="kl_v2":return super().__call__(output,ref,labels,pos,neg)
        ab,metrics=self.branch(output["z_ab"],ref,labels,pos,neg,.03)
        if output["z_abc"] is None:return ab,dict(ab=metrics)
        abc,second=self.branch(output["z_abc"],output["z_ab"].detach(),labels,pos,neg,.05)
        return .5*ab+.5*abc,dict(ab=metrics,abc=second)
