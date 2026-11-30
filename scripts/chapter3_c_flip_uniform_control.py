"""Match the learned aggregate bias scale without changing the block ratio."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_flip_replay as replay

c,s,region,d,mining=replay.c,replay.s,replay.region,replay.d,replay.mining


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>4000*1024**2
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args=s.rules.settings(True)
    model=s.intervention.build(args,torch.device('cuda')).eval()
    predictor=region.predictor.load_head().cuda().eval()
    agg=model.visual.aggregator
    state=torch.load(c.OUT/'weights.pt',weights_only=True,map_location='cpu')
    modified=torch.load(replay.OUT/'weights.pt',weights_only=True,map_location='cpu')
    heads,ratios={},{}
    for seed in mining.SEEDS:
        original=state[f'shared_{seed}']
        target=modified[f'flip_{seed}']['scale'].tanh()
        old=original['scale'].tanh()
        ratio=(target.norm()/old.norm()).item()
        router=c.SharedRouter(agg.proj_c.in_channels,agg.boqs).cuda().eval()
        router.load_state_dict(original)
        router.scale.copy_((old*ratio).clamp(-.999,.999).atanh())
        heads[f'uniform_{seed}']=router
        ratios[str(seed)]=ratio
    bank=torch.load(d.prev.prior.metric.OUT/'training_bank.pt',weights_only=True,mmap=True)
    schedule=s.read(args.diagnosis/'e3_low_rho/contract.json')['schedule']
    labels={int(r)//4:l for batch,ix in zip(schedule,bank['batches']) for r,l in zip(ix[::4],batch)}
    ds=d.head.freq.audit.MatchedPlaces(d.prev.dataset(args),s.read(args.cache/'contract.json')['train_indices'],99)
    held=torch.load(mining.OUT/'held_bank.pt',weights_only=True,mmap=True)
    g=held['gallery'].numpy()
    with np.load(mining.OUT/'held_events.npz') as old:
        anchors=old['anchors']
    observed=mining.gallery_rows(model,predictor,heads,ds,labels,bank,g)
    torch.testing.assert_close(observed['base'],held['banks']['base'],rtol=.001,atol=3e-5)
    report,events=mining.assess(observed,g,anchors,bank['coords'][mining.images(g)].numpy(),140)
    np.savez_compressed(replay.OUT/'uniform_events.npz',**events)
    s.write(replay.OUT/'uniform.json',dict(ratios=ratios,held=report))
    print(ratios,report,flush=True)


if __name__=='__main__':
    main()
