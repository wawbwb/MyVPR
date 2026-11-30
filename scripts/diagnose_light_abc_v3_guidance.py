"""Post-hoc GSV-only gradient diagnostics. No optimizer steps/public data."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
from copy import deepcopy
import fcntl
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_light_abc_v3 import (OUT, GPU, ObjectiveV3, create_arm, pack, open_cache,
    load_official, frozen_readout, regional_kl, tensor_hash, write)


def main():
    os.chdir(ROOT)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU and torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0] >= 10000*1024**2
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(.70)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False); torch.use_deterministic_algorithms(True)
    with Path('/tmp/chapter3_'+GPU+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        visual = load_official('.cache/boq_official_v1', '/home/wt/.cache/torch/hub/facebookresearch_dinov2_main', 'cuda')
        official_hash = tensor_hash(visual); banks, plan = open_cache(official_hash)
        model, _ = create_arm(visual.aggregator, 'ab', 'region_guided', 42)
        initial_b = deepcopy(model.b).eval()
        checkpoint = torch.load(OUT/'pilot/b_controls/ab_region_guided_final.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['online']); model.eval()
        before = tensor_hash(model); objective = ObjectiveV3(); records = []
        for step in range(1529, 1537):
            row = plan[step-1]
            maps, labels, pos, neg = pack(banks, row['places'], row['size'])
            with torch.no_grad():
                reference = frozen_readout(visual.aggregator, maps[1])
                _, scores, tiles = initial_b.scores(maps[1])
                initial_kl = regional_kl(dict(scores_6x6=scores, tiles_norm=tiles), reference, pos, neg)
            out = model(maps, visual.aggregator, return_aux=True)
            retrieval, _ = objective(out, reference, labels, pos, neg)
            kl = regional_kl(out, reference, pos, neg)
            params = tuple(model.b.parameters())
            gr = torch.autograd.grad(retrieval, params, retain_graph=True)
            gk = torch.autograd.grad(kl, params)
            nr2 = torch.stack([g.square().sum() for g in gr]).sum()
            nk2 = torch.stack([g.square().sum() for g in gk]).sum()
            dot = torch.stack([(a*b).sum() for a, b in zip(gr, gk)]).sum()
            cosine = dot/(nr2*nk2).sqrt().clamp_min(1e-30)
            assert torch.isfinite(cosine)
            records.append(dict(step=step, grid=row['size'], initial_b_kl=float(initial_kl), final_b_kl=float(kl.detach()),
                retrieval_b_gradient_norm=float(nr2.sqrt()), kl_b_gradient_norm=float(nk2.sqrt()), gradient_cosine=float(cosine)))
            del maps, out, retrieval, kl, gr, gk
        assert tensor_hash(model) == before and tensor_hash(visual) == official_hash
        result = dict(scope='post-hoc fixed final parameters on last8 GSV training schedule batches; no updates',
            records=records, mean_initial_kl=float(np.mean([r['initial_b_kl'] for r in records])),
            mean_final_kl=float(np.mean([r['final_b_kl'] for r in records])),
            mean_gradient_cosine=float(np.mean([r['gradient_cosine'] for r in records])),
            conflicting_batches=sum(r['gradient_cosine'] < 0 for r in records), total_batches=len(records),
            model_unchanged=True, official_unchanged=True, public_access=False,
            interpretation='Raw gradient conflict diagnostic, not a measurement of AdamW-preconditioned updates or all historical training steps')
        write(OUT/'posthoc_guidance_diagnostics.json', result)
        print(result, flush=True)


if __name__ == '__main__': main()
