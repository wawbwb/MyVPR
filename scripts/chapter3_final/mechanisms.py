import torch
from torch.nn import functional as F
from models.aggregators.salad import get_matching_probs
from src.chapter3_final.modules import (
    DELTA, assemble, cluster_decoupling, install_scdn, install_dicw,
    off_diagonal_cosines, pooled, scdn_layers, whiten,
)

ARMS = ('s25_scdn_bcd_dicw',)
ADDED = {ARMS[0]: 68672}


def configure_arm(model, arm):
    before = sum(p.numel() for p in model.parameters())
    install_dicw(install_scdn(model), get_matching_probs)
    assert sum(p.numel() for p in model.parameters()) - before == ADDED[arm]


def arm_loss(model, arm, images, labels, check=False):
    assert arm in ARMS
    token, raw = pooled(model.aggregator, model.backbone(images), get_matching_probs)
    unit = F.normalize(raw, dim=1)
    before = unit.transpose(1, 2)
    after = whiten(before)
    descriptor = assemble(token, after.transpose(1, 2).to(unit.dtype))
    with torch.autocast('cuda', enabled=False):
        descriptor = descriptor.float()
        pairs = model.miner(descriptor, labels)
        ms = model.loss_fn(descriptor, labels, pairs)
        cd = cluster_decoupling(before)
        metrics = {}
        if check:
            with torch.no_grad():
                assert torch.isfinite(descriptor).all()
                metrics = {
                    'pre_white_cosine_squared': float(off_diagonal_cosines(before.float()).square().mean()),
                    'post_white_cosine_squared': float(off_diagonal_cosines(after).square().mean()),
                }
                assert 0 <= metrics['post_white_cosine_squared'] < metrics['pre_white_cosine_squared']
    return ms + cd, torch.stack((ms.detach(), cd.detach())), metrics
