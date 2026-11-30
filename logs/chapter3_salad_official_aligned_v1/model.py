"""Offline Meta FT4 backbone plus unmodified upstream official SALAD aggregator."""
from pathlib import Path
import importlib.util
import torch
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'logs/chapter3_salad_official_base'
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('readonly_base_model',BASE/'model.py')
official=load('aligned_upstream_salad',Path(__file__).resolve().parent/'official_snapshot/models/aggregators/salad.py')
class AlignedBase(old.SaladBase):
    def __init__(self,out):
        super().__init__(out)
        # Preserve exactly the old seeded parameter initialization and RNG stream.
        state=self.salad.state_dict();rng=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
        try:
            self.salad=official.SALAD(num_channels=768,num_clusters=64,cluster_dim=128,token_dim=256,dropout=.3)
            self.salad.load_state_dict(state,strict=True)
            assert all(torch.equal(v,self.salad.state_dict()[k]) for k,v in state.items())
        finally:torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda)
        self.train()
    def tail(self,tokens,grid):
        x=tokens
        for block in self.dino.blocks[8:]:x=block(x)
        x=self.dino.norm(x)
        spatial=x[:,1:].transpose(1,2).reshape(len(x),768,*grid).contiguous()
        # Upstream already outputs an L2-normalized descriptor; no extra renormalization.
        return self.salad((spatial,x[:,0])).float()
