import torch

from src.models.chapter3_independent_readout import independent_aggregate, mix_descriptor
from src.models.chapter3_injection import InjectionFactorialNeck
from test_conditional_complement import ToyAnchor, features


def test_zero_complement_matches_nonzero_warm_and_receives_gradient():
    torch.manual_seed(42)
    neck = InjectionFactorialNeck(ToyAnchor(), 'cross_shared', channels=8, dim=4, rank=2)
    with torch.no_grad():
        neck.up.weight.mul_(200)
    for name,p in neck.named_parameters():
        p.requires_grad_(name.startswith('complement.'))
    class Model:
        def __init__(self, neck):
            self.neck=neck

        def readout(self,x):
            return torch.nn.functional.normalize(x.flatten(1),dim=-1)
    model=Model(neck)
    layers=features()
    warm=model.readout(neck(layers)[0])
    out,delta=independent_aggregate(model,*layers)
    torch.testing.assert_close(out,warm,atol=1e-6,rtol=0)
    assert torch.count_nonzero(delta)==0
    (out[:,0].sum()).backward()
    assert any(bool((b.up.weight.grad!=0).any()) for b in neck.complement.branches)
    assert neck.up.weight.grad is None


def test_descriptor_difference_uses_own_vanilla_reference():
    warm=torch.tensor([[1.,0.]])
    vanilla=torch.tensor([[0.,1.]])
    independent=torch.tensor([[1.,0.]])
    torch.testing.assert_close(mix_descriptor(warm,vanilla,independent),
                               torch.tensor([[2.,-1.]])/5**.5)
