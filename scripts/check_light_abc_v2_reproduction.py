"""Read checkpoint tensors only: verify fresh formal seed42 reproduces pilot."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib
import json
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/chapter3_light_abc_v2'


def digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode()); h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    result = {}
    for pilot, formal in [('a_v2', 'a42'), ('ab_v2', 'ab42'), ('abc_c12', 'abc42')]:
        p = torch.load(OUT/'pilot'/(pilot+'_final.pt'), map_location='cpu', weights_only=True)
        f = torch.load(OUT/'formal'/(formal+'_final.pt'), map_location='cpu', weights_only=True)
        assert p['step'] == f['step'] == 1536
        result[pilot+'->'+formal] = {}
        for branch in ('online', 'ema'):
            equal = set(p[branch]) == set(f[branch]) and all(torch.equal(p[branch][k], f[branch][k]) for k in p[branch])
            result[pilot+'->'+formal][branch] = dict(exact_tensor_equal=equal, pilot_hash=digest(p[branch]), formal_hash=digest(f[branch]))
    result['passed'] = all(v['exact_tensor_equal'] for name, item in result.items() for v in item.values())
    (OUT/'deterministic_reproduction.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
