import torch
from src.models.consensus_matching import ConsensusMatching
from scripts.audit_consensus_intervention import interventions


def test_native_reproduction_and_mode_preservation():
    torch.manual_seed(7)
    m=ConsensusMatching(dim=12,width=4).eval()
    torch.nn.init.normal_(m.output.weight,std=.1)
    x=torch.randn(1,10,12);y=torch.randn(1,9,12)
    with torch.no_grad():
        expected=m(x,y);states,stats=interventions(m,(x,y))
    assert m.mode=='spatial'
    assert torch.equal(expected[0],states['spatial'][0])
    assert torch.equal(expected[1],states['spatial'][1])
    assert states['bypass'][0] is x
    assert stats['zero_context_attention_tv']>0
    assert stats['shuffled_attention_tv']>0


def test_zero_output_preserves_all_states():
    m=ConsensusMatching(dim=12,width=4)
    x=torch.randn(1,10,12);y=torch.randn(1,9,12)
    with torch.no_grad():states,_=interventions(m,(x,y))
    for a,b in states.values():
        assert torch.equal(a,x)
        assert torch.equal(b,y)
