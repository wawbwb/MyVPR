"""Read-only GSV-heldout diagnostics; no training or public-data evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import fcntl
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.official_boq import load_official
from src.models.light_abc_vpr import LightABCVPR, frozen_readout
from scripts.train_light_abc_vpr import GPU, OUT, CACHE, tensor_hash, write


def describe(values):
    x = np.concatenate(values).reshape(-1)
    return dict(mean=float(x.mean()), median=float(np.median(x)), p95=float(np.quantile(x, .95)), maximum=float(x.max()))


@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 8000*1024**2
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False); torch.use_deterministic_algorithms(True)
    with Path('/tmp/chapter3_'+GPU+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        visual = load_official('.cache/boq_official_v1', '/home/wt/.cache/torch/hub/facebookresearch_dinov2_main', 'cuda')
        agg = visual.aggregator; before = tensor_hash(visual)
        result = dict(scope='GSV disjoint heldout 128 places x4 views, online fixed final1536, no model selection', grids={})
        models = {}
        for name, kind in [('a42', 'a'), ('ab42', 'ab'), ('abc42', 'abc'), ('abc43', 'abc'), ('abc44', 'abc')]:
            state = torch.load(OUT/(name+'_final.pt'), map_location='cpu', weights_only=True)
            assert state['step'] == 1536
            model = LightABCVPR(agg, kind).cuda().eval(); model.load_state_dict(state['online'])
            models[name] = model
        for grid in (23, 20):
            arrays = [np.load(CACHE/str(grid)/f'l{k}.npy', mmap_mode='r') for k in (10, 12)]
            outputs = {name: {} for name in models}
            def add(name, key, value):
                outputs[name].setdefault(key, []).append(value.detach().float().reshape(-1).cpu().numpy())
            handles = []
            for name, model in models.items():
                if model.c is None: continue
                for index, head in enumerate(model.c.q_adapt_up):
                    block = agg.boqs[index]; q0 = block.queries
                    q_base = block.norm_q(q0+block.self_attn(q0, q0, q0)[0])
                    reference_norm = q_base.norm(dim=-1)
                    def hook(module, inputs, output, name=name, index=index, reference_norm=reference_norm):
                        add(name, f'query{index}_relative_shift', .15*output.norm(dim=-1)/reference_norm)
                    handles.append(head.register_forward_hook(hook))
            for begin in range(16384, 16896, 64):
                maps = tuple(torch.from_numpy(np.array(x[begin:begin+64], copy=True)).cuda().float() for x in arrays)
                base = frozen_readout(agg, maps[1])
                for name, model in models.items():
                    out = model(maps, agg, return_aux=True); ab = out['z_ab']
                    add(name, 'ab_vs_boq_cosine_distance', (1-F.cosine_similarity(ab, base)).clamp_min(0))
                    add(name, 'image_residual_ratio', out['delta'].flatten(1).norm(dim=1)/maps[1].flatten(1).norm(dim=1))
                    add(name, 'gate_mean_per_image', out['gate'].flatten(1).mean(1))
                    add(name, 'gate_lt_point1_fraction', (out['gate'] < .1).float().flatten(1).mean(1))
                    add(name, 'gate_gt_1point9_fraction', (out['gate'] > 1.9).float().flatten(1).mean(1))
                    if out['z_abc'] is not None:
                        add(name, 'abc_vs_own_ab_cosine_distance', (1-F.cosine_similarity(out['z_abc'], ab)).clamp_min(0))
                        add(name, 'abc_vs_boq_cosine_distance', (1-F.cosine_similarity(out['z_abc'], base)).clamp_min(0))
            for handle in handles: handle.remove()
            result['grids'][str(grid)] = {name: {key: describe(values) for key, values in statistics.items()} for name, statistics in outputs.items()}
            for name, model in models.items():
                if model.c is not None:
                    result['grids'][str(grid)][name]['attention_bias_absolute_ceiling'] = (.5*model.c.scale.tanh().abs()).cpu().tolist()
        assert tensor_hash(visual) == before
        result['official_frozen_unchanged'] = True
        write(OUT/'gsv_diagnostics.json', result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
