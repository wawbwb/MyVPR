"""Training-only frozen-Warm gallery targets for Chapter 3."""
import numpy as np
import torch
from torch.nn import functional as F

from src.slgd_hard_protocol import distance_metres

MIN_METRES = 25.
TEMPERATURE = .05
RANK_WEIGHT = 1.


@torch.no_grad()
def mine(bank, coordinates, query_rows):
    """Best other view and best GPS-safe different-place view."""
    q = torch.as_tensor(query_rows, device=bank.device)
    gallery = torch.arange(len(bank), device=bank.device)
    scores = bank[q] @ bank.T
    same = q[:, None] // 4 == gallery[None, :] // 4
    positive_score, positive = scores.masked_fill(
        ~(same & (q[:, None] != gallery[None, :])), -torch.inf).max(dim=1)
    far = torch.as_tensor(distance_metres(coordinates[query_rows], coordinates) >= MIN_METRES,
                          device=bank.device)
    negative_score, negative = scores.masked_fill(~(far & ~same), -torch.inf).max(dim=1)
    if not bool(torch.isfinite(positive_score).all() and torch.isfinite(negative_score).all()):
        raise ValueError('Missing same-place positive or GPS-safe negative')
    return positive, negative, positive_score - negative_score


def ranking_loss(query, positive, negative, error):
    """Use only rows misranked by Warm; frozen targets, gradient through query."""
    margin = (query * (positive - negative)).sum(dim=1)
    values = TEMPERATURE * F.softplus(-margin / TEMPERATURE)
    return (values * error).sum() / error.sum().clamp_min(1), margin
