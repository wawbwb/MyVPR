import torch

from scripts.chapter3_complement_probe import best_pair, changes


def test_full_gallery_positive_and_negative_with_empty_ground_truth():
    s = torch.tensor([[.4, .9, .5], [.8, .1, .6], [.6, .5, .4]])
    pos, neg = best_pair(s, [[0, 2], [], [0]])
    torch.testing.assert_close(pos, torch.tensor([.5, -torch.inf, .6]))
    torch.testing.assert_close(neg, torch.tensor([.9, .8, .5]))


def test_paired_margin_ignores_unavailable_and_unselected_queries():
    import numpy as np

    result = changes([.3, .1, None, .8], [.2, .3, .2, .2], np.array([1, 1, 1, 0], bool))
    assert (result['n'], result['positive'], result['negative']) == (2, 1, 1)
