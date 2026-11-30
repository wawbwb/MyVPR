"""Factorial query/reference ablation for frozen shared BoQ attention."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_query_region_public as public

c, s, region = public.c, public.s, public.region
OUT = Path('logs/chapter3_c_query_region_endpoints_v1')
SEEDS = (42, 43, 44)


def encode(dataset, base):
    model = s.intervention.build(s.rules.settings(True), torch.device('cuda')).eval()
    predictor = region.predictor.load_head().cuda().eval()
    agg = model.visual.aggregator
    state = torch.load(c.OUT/'weights.pt', weights_only=True, map_location='cpu')
    heads = {}
    for seed in SEEDS:
        router = c.SharedRouter(agg.proj_c.in_channels, agg.boqs).cuda().eval()
        router.load_state_dict(state[f'shared_{seed}'])
        heads[seed] = router
    pending = {seed:OUT/f'descriptors_{seed}.partial.npy' for seed in SEEDS}
    arrays = {seed:np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=base.shape)
              for seed,path in pending.items()}
    for step, (images, ids) in enumerate(DataLoader(dataset, batch_size=4, num_workers=4)):
        feat = c.prior.extract(model, predictor, images, ids.tolist())
        values = public.read_many(agg, feat, heads)
        if step%500 == 0:
            np.testing.assert_allclose(model.readout(feat).cpu().numpy(),base[ids.numpy()],rtol=.001,atol=3e-5)
            print('encoded',int(ids[-1])+1,'/',len(dataset),flush=True)
        for seed,v in values.items():
            arrays[seed][ids.numpy()] = v.cpu().numpy()
    for array in arrays.values():
        array.flush()
    del array,arrays
    for seed,path in pending.items():
        path.replace(OUT/f'descriptors_{seed}.npy')


def evaluate(gallery, queries, truth):
    db = torch.from_numpy(gallery).cuda()
    rows, hits = [], []
    for start in range(0,len(queries),48):
        query = torch.from_numpy(queries[start:start+48]).cuda()
        ranking = (query@db.T).topk(10).indices.cpu().numpy()
        rows.append(ranking[:,0])
        for row,gt in zip(ranking,truth[start:start+len(query)]):
            hits.append([np.isin(row[:k],gt).any() for k in (1,10)])
    return np.concatenate(rows), np.asarray(hits)


def pair_scores(base,changed,queries,gallery,positive,impostor,rows):
    query = queries[rows]
    refs = gallery[np.stack((positive[rows],impostor[rows]),axis=1)]
    states = {}
    for name,a,b in [('base',base,base),('query',changed,base),
                     ('gallery',base,changed),('both',changed,changed)]:
        values = np.einsum('bd,bkd->bk',a[query],b[refs])
        states[name] = values
    return states


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU
    assert torch.cuda.mem_get_info()[0]>3600*1024**2
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    for ds,entry in zip(s.retrieval.benchmark_datasets(322),public.profile.m.graph.public_banks()):
        tag,uniform,q,g,truth,_,_=entry
        if not tag.startswith('pitts30k-val'):
            continue
        base = np.empty_like(uniform)
        assert s.retrieval.load_shards(region.OUT/tag/'predicted',len(ds),base)==len(ds)
        del uniform
        paths = {seed:OUT/f'descriptors_{seed}.npy' for seed in SEEDS}
        if not all(path.exists() for path in paths.values()):
            encode(ds,base)
        positive,baseline = evaluate(base[g],base[q],truth)
        with np.load(public.OUT/f'{tag}_hits.npz') as archived:
            np.testing.assert_array_equal(baseline,archived['base'])
            rank2 = archived['baseline_rank2']
            regress = np.logical_and.reduce([~archived[f'shared_{seed}'][:,0]&baseline[:,0] for seed in SEEDS])
            focus = np.flatnonzero(regress)
            result = {'base':baseline}
            report = {}
            paired = {}
            for seed,path in paths.items():
                changed = np.load(path,mmap_mode='r')
                assert changed.shape==base.shape
                scores = {}
                top = {}
                for arm,x,y in [('query',changed,base),('gallery',base,changed),('both',changed,changed)]:
                    top[arm],hits = evaluate(y[g],x[q],truth)
                    result[f'{arm}_{seed}'] = hits
                    scores[arm] = dict(correct=hits.sum(0).tolist(),fixed=(hits&~baseline).sum(0).tolist(),
                                       lost=(~hits&baseline).sum(0).tolist(),rank2_fixed=int((hits[:,0]&rank2).sum()),
                                       common_losses=int((~hits[focus,0]).sum()))
                np.testing.assert_array_equal(result[f'both_{seed}'],archived[f'shared_{seed}'])
                pairs = pair_scores(base,changed,q,g,positive,top['both'],focus)
                values = {k:v[:,0]-v[:,1] for k,v in pairs.items()}
                interaction = values['both']-values['query']-values['gallery']+values['base']
                cases = []
                for i,row in enumerate(focus):
                    cases.append(dict(query=int(q[row]),correct=int(g[positive[row]]),
                                      impostor=int(g[top['both'][row]]),
                                      same_pair_scores={k:v[i].tolist() for k,v in pairs.items()},
                                      same_pair_margin={k:float(v[i]) for k,v in values.items()},
                                      full_gallery_correct={arm:bool(result[f'{arm}_{seed}'][row,0])
                                                            for arm in top},
                                      interaction=float(interaction[i])))
                paired[str(seed)] = cases
                report[str(seed)] = scores
                print(seed,scores,flush=True)
        np.savez_compressed(OUT/'hits.npz',**result,baseline_rank2=rank2,focus=focus)
        s.write(OUT/'summary.json',dict(baseline=baseline.sum(0).tolist(),results=report,cases=paired))


if __name__=='__main__':
    main()
