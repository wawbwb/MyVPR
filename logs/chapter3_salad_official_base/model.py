"""Original Meta DINOv2-B/14 FT4 + repository official SALAD, offline only."""
from pathlib import Path
from unittest.mock import patch
import json
import torch
from torch import nn
from torch.nn import functional as F
from src.models.aggregators.salad import SALAD

class SaladBase(nn.Module):
    def __init__(self,out):
        super().__init__()
        source=Path.home()/'.cache/torch/hub/facebookresearch_dinov2_main'
        weights=Path.home()/'.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth'
        if not source.is_dir() or not weights.is_file():
            raise FileNotFoundError('Original Meta offline source/weights missing; no downloading or random backbone training allowed')
        def no_network(*a,**k):raise RuntimeError('Network download prohibited')
        with patch('socket.create_connection',side_effect=no_network),patch('torch.hub.download_url_to_file',side_effect=no_network):
            self.dino=torch.hub.load(str(source),'dinov2_vitb14',source='local',pretrained=False)
            self.dino.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.dino.requires_grad_(False)
        for block in self.dino.blocks[8:]:block.requires_grad_(True)
        self.dino.norm.requires_grad_(True)
        self.salad=SALAD(num_channels=768,num_clusters=64,cluster_dim=128,token_dim=256,dropout=.3)
        self.train()
        (out/'backbone_source.json').write_text(json.dumps(dict(source=str(source),weights=str(weights),provenance='Original Meta dinov2_vitb14',offline=True,hashes=False),indent=2))

    def train(self,mode=True):
        super().train(mode)
        self.dino.patch_embed.eval()
        for block in self.dino.blocks[:8]:block.eval()
        return self

    @torch.no_grad()
    def prefix(self,images):
        x=self.dino.prepare_tokens_with_masks(images)
        for block in self.dino.blocks[:8]:
            assert not block.training
            x=block(x)
        return x.detach()

    def tail(self,tokens,grid):
        x=tokens
        for block in self.dino.blocks[8:]:x=block(x)
        x=self.dino.norm(x)
        spatial=x[:,1:].transpose(1,2).reshape(len(x),768,*grid).contiguous()
        return F.normalize(self.salad((spatial,x[:,0])).float(),dim=1)

    def forward(self,images):
        grid=tuple(v//14 for v in images.shape[-2:])
        return self.tail(self.prefix(images),grid)

    def trainable(self):return [p for p in self.parameters() if p.requires_grad]
