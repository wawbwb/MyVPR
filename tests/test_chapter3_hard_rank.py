import numpy as np
import torch

from scripts.chapter3_hard_rank import ARMS, summarize_pairs
from src.chapter3_hard_rank import mine, ranking_loss


def test_mining_excludes_self_same_place_and_unsafe_different_place():
    bank = torch.nn.functional.normalize(torch.tensor([
        [1., 0.], [.8, .6], [0., 1.], [-1., 0.],
        [1., 0.], [1., 0.], [1., 0.], [1., 0.],
        [.99, .01], [.9, .1], [.5, .5], [0., 1.],
    ]), dim=1)
    gps = np.asarray([[0., 0.]]*4 + [[0., .00001]]*4 + [[0., .001]]*4)
    p, n, margin = mine(bank, gps, np.array([0]))
    assert p.item() == 1 and n.item() == 8 and margin.item() < 0


def test_only_wrong_rankings_supply_auxiliary_gradient():
    query = torch.zeros(2, 2, requires_grad=True)
    positive = torch.tensor([[1., 0.], [1., 0.]])
    negative = torch.tensor([[0., 1.], [0., 1.]])
    loss, _ = ranking_loss(query, positive, negative, torch.tensor([True, False]))
    loss.backward()
    assert query.grad[0, 0] < 0 and query.grad[0, 1] > 0
    assert torch.count_nonzero(query.grad[1]) == 0
    loss, _ = ranking_loss(query, positive, negative, torch.tensor([False, False]))
    assert loss.item() == 0


def test_factorial_reads_correct_pairings():
    rows = dict(zip(ARMS, ([False, False, True], [False, True, True],
                          [True, False, False], [True, True, True])))
    result = summarize_pairs(rows, rows['last_ms'], rows['last_ms'])
    assert result['contrasts']['cross_effect_with_rank']['net'] == 2
    assert result['contrasts']['rank_effect_with_cross']['net'] == 1
    assert result['interaction_net'] == 1


def test_smoke_validates_gallery_before_slicing_schedule(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import chapter3_hard_rank as study

    warm_path, root = tmp_path/'warm', tmp_path/'run'
    bank_path = root/'gallery'
    full = dict(metadata={}, train_places=['train'], benchmark_metadata={},
                checkpoint_sha256='official', versions={}, schedule=[[i] for i in range(512)]*4,
                local_dino_sources={}, code={})
    warm = {**full, 'arm': 'last_only', 'fusion_layers': [12, 12, 12]}
    before_slice = {**full, 'policy': study.POLICY, 'warm_completed_sha256': 'completed.json',
                    'warm_checkpoint_sha256': 'last.pt', 'code': {}}
    worker_args = SimpleNamespace(stage='smoke', command='train', arm='last_rank',
                                  warm_start=warm_path, root=root, workers=4)
    bank = study.gallery_contract(before_slice, worker_args)
    monkeypatch.setattr(study, 'base_contract', lambda *_: (full.copy(), 'data', 'cache'))
    monkeypatch.setattr(study, 'SOURCES', ())
    monkeypatch.setattr(study, 'verify', lambda path: {warm_path: warm, bank_path: bank}[path])
    monkeypatch.setattr(study, 'sha', lambda path: path.name)
    monkeypatch.setattr(study, 'read', lambda path: (
        {'final_parameter_sha256': study.WARM_PARAMETER_SHA, 'checks': {'valid': True}}
        if path.parent == warm_path else {'smoke_rows': list(range(8))}))
    c, data, cache = study.study_contract(worker_args)
    assert c['schedule'] == full['schedule'][:8]
    assert c['gallery_seal'] == 'completed.json'
    assert (data, cache) == ('data', 'cache')
