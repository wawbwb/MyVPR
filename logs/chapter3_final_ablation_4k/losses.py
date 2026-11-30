"""GPS-filtered batch-hard hinge with an exact zero-gradient dead zone."""
import torch
from scripts.train_light_abc_vpr import gps_distance


def margin_term(z,labels,coordinates):
    same=labels[:,None]==labels[None]
    pos=same&~torch.eye(len(labels),device=z.device,dtype=torch.bool)
    neg=~same&torch.from_numpy(gps_distance(coordinates)>=25.).to(z.device)
    valid=pos.any(1)&neg.any(1)
    if not valid.any():return z.sum()*0.
    sim=z@z.T
    positive=sim.masked_fill(~pos,torch.inf).amin(1)
    negative=sim.masked_fill(~neg,-torch.inf).amax(1)
    return torch.relu(.10+negative[valid]-positive[valid]).mean()
