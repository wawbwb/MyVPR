import numpy as np
import pytest
import torch
from scripts.audit_consensus_evidence import grid_coherence,candidate_statistics,pair_evidence
from src.models.consensus_matching import ConsensusMatching


def test_coherence_identity_and_collapsed():
    assert float(grid_coherence(torch.arange(9)[None]))==1.
    assert float(grid_coherence(torch.zeros(1,9,dtype=torch.long)))==0.
    with pytest.raises(ValueError):grid_coherence(torch.arange(8)[None])


def test_reference_positive_uses_frozen_scores_not_evidence():
    result=candidate_statistics([0.,10.,2.],[True,True,False],[5.,1.,6.])
    assert result['frozen_selected_positive']==0
    assert result['selected_margin']==-2.
    assert result['top1_correct']
    assert result['positive_negative_auc']==.5
    assert candidate_statistics([1.,1.],[True,False],[0.,2.])['positive_negative_auc']==.5


def test_evidence_finite_preserves_mode():
    torch.manual_seed(42)
    model=ConsensusMatching(dim=12,width=4)
    with torch.no_grad():result=pair_evidence(model,(torch.randn(1,10,12),torch.randn(1,9,12)))
    assert model.mode=='spatial'
    assert all(np.isfinite(v) for v in result.values())
    assert 0<=result['grid_coherence']<=1
