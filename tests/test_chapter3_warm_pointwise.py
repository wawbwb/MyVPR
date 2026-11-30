import torch
from torch import nn

from src.models.chapter3_warm_pointwise import PointwiseNine, strip_spatial
from src.models.hcen_followup import build_model


def test_same_weight_objects_active_without_neighbor_pixel_dependency():
    old=nn.Conv2d(12,12,3,padding=1,groups=12)
    op=PointwiseNine(old)
    x=torch.randn(2,12,3,3,generator=torch.Generator().manual_seed(92))
    y=x.clone()
    y[:,:,0,0]+=1000
    torch.testing.assert_close(op(x)[:,:,1,1],op(y)[:,:,1,1],rtol=0,atol=0)
    op(x).sum().backward()
    assert op.weight is old.weight and op.bias is old.bias
    assert torch.all(op.weight.grad!=0)


def test_all_six_warm_spatial_operators_replaced_without_adding_parameters():
    model=build_model(nn.Identity(),'conv',42)
    before={name:p for name,p in model.neck.named_parameters()}
    strip_spatial(model.neck)
    after=dict(model.neck.named_parameters())
    assert before.keys()==after.keys() and all(before[k] is after[k] for k in before)
    assert sum(isinstance(m,PointwiseNine) for m in model.neck.modules())==6
