import pytest
import torch

from scripts.chapter3_hard_rank_protection import compare_outcomes,protect


def test_protection_only_penalizes_margin_drop_on_vulnerable_warm_correct_rows():
    warm=torch.tensor([-.01,.02,.03,.08])
    current=torch.tensor([-.03,.017,.031,.01],requires_grad=True)
    loss,selected,active=protect(current,warm)
    assert selected.tolist()==[False,True,True,False]
    assert active.tolist()==[False,True,False,False]
    assert loss.item()==pytest.approx(.001)
    loss.backward()
    assert current.grad.tolist()==[0,-.5,0,0]


def test_corrected_and_regressed_sets_track_same_queries():
    row=compare_outcomes([False,True,True],[True,False,True],[True,True,True])
    assert row['retained_rank_corrections']==[0]
    assert row['recovered_rank_regressions']==[1]
