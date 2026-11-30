"""Learn the magnitude of a fixed reciprocal gallery update from retrieval margins."""
import fcntl
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chapter3_c_neighbor_reliability as prior
from scripts.chapter3_c_neighbor_reliability_relative import relative_features
from src.slgd_hard_protocol import distance_metres

fixed, shared = prior.fixed, prior.shared
OUT = Path('logs/chapter3_c_retrieval_gate_v1')
SEED, STEPS, CAP = 42, 512, 0.05


class NodeGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 16))
        self.node = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, features, mutual, eligible):
        edges = self.edge(features) * mutual.unsqueeze(-1)
        pooled = edges.sum(1) / mutual.sum(1, keepdim=True).clamp_min(1)
        return self.node(pooled).flatten().sigmoid() * eligible


def geometry(database, ids, scores):
    directions, common, _ = fixed.directions(database, ids, scores)
    features, mutual = relative_features(ids, scores)
    return (torch.from_numpy(directions['reciprocal']).cuda(),
            tuple(torch.from_numpy(x).cuda() for x in (features, mutual, common)))


def coefficients(gate):
    length = CAP * gate
    return 1 - length.square()/2, length * (1 - length.square()/4).sqrt()


def training_partition(data, places, name):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    refs = places * 4 + 3
    queries = (places[:, None] * 4 + np.arange(3)).flatten()
    positive = torch.arange(len(places), device='cuda').repeat_interleave(3)
    db = data['values'][refs].cuda()
    q = data['values'][queries].cuda()
    original_out = fixed.OUT
    try:
        fixed.OUT = OUT
        ids, scores = fixed.graph(db, folder)
    finally:
        fixed.OUT = original_out
    direction, features = geometry(db, ids, scores)
    base, tangent = q @ db.T, q @ direction.T
    qc, gc = data['coords'][queries].numpy(), data['coords'][refs].numpy()
    valid = np.concatenate([distance_metres(c, gc) >= 25 for c in np.array_split(qc, (len(qc)+127)//128)])
    negatives = torch.from_numpy(valid).cuda()
    negatives.scatter_(1, positive[:, None], False)
    assert negatives.any(1).all()
    return features, base, tangent, negatives, positive


def margins(partition, gate, rows):
    _, base, tangent, negatives, positive = partition
    cos, sin = coefficients(gate)
    scores = base[rows] * cos + tangent[rows] * sin
    return (scores.gather(1, positive[rows, None]).flatten()
            - scores.masked_fill(~negatives[rows], -torch.inf).amax(1))


def fit():
    path = prior.SOURCE / 'training_bank.pt'
    assert shared.sha(path) == shared.read(prior.SOURCE/'training_bank.json')['sha256']
    data = torch.load(path, map_location='cpu', weights_only=True)
    count = len(data['values']) // 4
    assert torch.equal(data['labels'], torch.arange(count).repeat_interleave(4))
    order = np.random.default_rng(SEED).permutation(count)
    train = training_partition(data, np.sort(order[:int(.6*count)]), 'train')
    hold = training_partition(data, np.sort(order[int(.8*count):]), 'validation')
    torch.manual_seed(SEED)
    model = NodeGate().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    for step in range(STEPS):
        rows = torch.randint(len(train[-1]), (96,), device='cuda')
        margin = margins(train, model(*train[0]), rows)
        loss = F.softplus((.03-margin)/.02).mean()
        if not loss.isfinite():
            raise ValueError('Invalid loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        diag = {}
        for name, part in [('train', train), ('validation', hold)]:
            gate = model(*part[0])
            rows = torch.arange(len(part[-1]), device='cuda')
            for arm, v in variants(gate, part[0][-1]).items():
                m = margins(part, v, rows)
                diag[name+'_'+arm] = dict(correct=int((m>0).sum()), queries=len(m),
                                          loss=float(F.softplus((.03-m)/.02).mean()))
    shared.write(OUT/'training.json', diag)
    shared.readout.atomic_save(OUT/'gate.pt', model.state_dict())
    return model


def variants(gate, eligible):
    valid = eligible.nonzero().flatten()
    perm = np.random.default_rng(SEED).permutation(len(valid))
    shuffled = gate.clone()
    shuffled[valid] = gate[valid[perm]]
    return dict(base=torch.zeros_like(gate), fixed=eligible.float(), learned=gate,
                uniform=eligible * gate[valid].mean(), shuffled=shuffled)


@torch.inference_mode()
def evaluate(bank, model):
    tag, values, q, g, gt, archived, coords = bank
    old, folder = prior.FIXED_SOURCE/tag, OUT/tag
    shared.verify(old)
    folder.mkdir(exist_ok=True)
    db, queries = (torch.from_numpy(values[ix]).cuda() for ix in (g, q))
    with np.load(old/'graph.npz') as graph:
        direction, features = geometry(db, graph['ids'], graph['scores'])
    gate = model(*features)
    eligible = features[-1]
    coord = (None, None) if coords is None else (coords[q], coords[g])
    rows = {}
    output = torch.empty_like(db)
    for arm, v in variants(gate, eligible).items():
        cos, sin = coefficients(v)
        for i in range(0, len(db), 128):
            s = slice(i,i+128)
            y = F.normalize(cos[s,None]*db[s] + sin[s,None]*direction[s], dim=1)
            output[s] = torch.where(v[s,None]>0, y, db[s])
            if ((output[s]-db[s]).norm(dim=1)-CAP*v[s]).abs().max()>2e-6:
                raise ValueError('Displacement mismatch')
        row = fixed.retrieve(queries, output, gt, *coord)
        rows[arm] = row['outcomes']
        if arm == 'base' and rows[arm] != archived:
            raise ValueError('Baseline mismatch')
        if arm == 'fixed' and rows[arm] != shared.read(old/'reciprocal_0.05.json')['outcomes']:
            raise ValueError('Fixed graph mismatch')
        shared.write(folder/(arm+'.json'), row)
        print(tag, arm, row['correct'], flush=True)
    def summarize(outcomes):
        return dict(counts={k:sum(v) for k,v in outcomes.items()},
                    learned_vs={k:shared.exact_paired(v,outcomes['learned'])
                                for k,v in outcomes.items() if k!='learned'})
    result = summarize(rows)
    result['gate_quantiles'] = torch.quantile(gate[eligible], torch.tensor([0.,.25,.5,.75,1.],device='cuda')).tolist()
    if tag.startswith('pitts'):
        subset = shared.audit_query_subset()
        result['yaw'] = summarize({k:[v[i] for i in subset] for k,v in rows.items()})
    return result


def main():
    os.chdir(ROOT)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = shared.budget.GPU
        free = int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                                            '--format=csv,noheader,nounits'],text=True))
        if free < 4096 or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
            raise RuntimeError(f'GPU identity or memory check failed: {free} MiB')
        torch.cuda.set_per_process_memory_fraction(.16)
        shared.open_contract(OUT, dict(code=shared.code_hash(Path(__file__)), seed=SEED,
            steps=STEPS, cap=CAP, graph=shared.sha(prior.FIXED_SOURCE/'completed.json'),
            bank=shared.sha(prior.SOURCE/'training_bank.json'), split='60/20 unused/20',
            loss='softplus((0.03 - positive + hardest GPS-safe negative)/0.02)'), True)
        if (OUT/'completed.json').exists():
            shared.verify(OUT)
            return
        model = fit()
        results = {}
        for bank in fixed.public_banks():
            results[bank[0]] = evaluate(bank, model)
        bank = fixed.gsv_bank()
        results[bank[0]] = evaluate(bank, model)
        shared.write(OUT/'comparison.json', results)
        shared.write(OUT/'progress.json', dict(phase='complete'))
        shared.seal(OUT)


if __name__ == '__main__':
    main()
