"""Validate matched initialization, information routing, and paired contrasts."""
from copy import deepcopy

import pytest
import torch

from scripts.chapter3_injection import summarize_pairs
from src.conditional_complement_protocol import named_hash
from src.models.chapter3_injection import ARMS, InjectionFactorialNeck, inject
from src.models.conditional_complement import AnchoredConditionalNeck
from test_conditional_complement import ToyAnchor, activate_complement, features


def build(original, arm):
    torch.manual_seed(42)
    return InjectionFactorialNeck(deepcopy(original), arm, channels=8, dim=4, rank=2)


def test_same_parameters_and_nonzero_warm_prediction():
    layers = features()
    original = ToyAnchor()
    expected, expected_residual = original(layers[-1])
    assert bool(expected_residual.any())
    hashes = set()
    for arm in ARMS:
        neck = build(original, arm)
        hashes.add(named_hash(dict(neck.named_parameters())))
        actual, _, residual = neck(layers)
        assert torch.equal(actual, expected)
        assert torch.equal(residual, expected_residual)
        assert not any(p.requires_grad for p in neck.aux.parameters())
    assert len(hashes) == 1


@pytest.mark.parametrize('arm, legacy_arm', [
    ('last_shared', 'b_last_condition'), ('cross_shared', 'c_cross_condition')])
def test_shared_cell_reproduces_old_formula_with_active_complement(arm, legacy_arm):
    layers = features()
    original = ToyAnchor()
    current = build(original, arm)
    old = AnchoredConditionalNeck(deepcopy(original), legacy_arm, channels=8, dim=4, rank=2)
    activate_complement(current)
    old.load_state_dict(current.state_dict(), strict=True)
    assert torch.equal(current(layers)[0], old(layers)[0])


@pytest.mark.parametrize('arm', ARMS)
def test_cross_depth_is_the_only_input_routing_difference(arm):
    layers = features()
    neck = build(ToyAnchor(), arm)
    activate_complement(neck)
    altered = (layers[0].square(), layers[1].flip(-1), layers[2])
    assert (not torch.equal(neck(layers)[0], neck(altered)[0])) is ARMS[arm][0]


@pytest.mark.parametrize('split', [False, True])
def test_cap_holds_per_position_even_for_saturated_and_zero_energy_inputs(split):
    last = features()[0]
    last[:, :, 0, 0] = 0.
    anchor = 100 * features()[1]
    addition = -100 * features()[2]
    residual = inject(last, anchor, addition, split)
    assert torch.all(residual.norm(dim=1) <= .025 * last.norm(dim=1) + 1e-7)
    assert torch.count_nonzero(residual[:, :, 0, 0]) == 0


def test_split_has_gradient_at_zero_addition_with_saturated_anchor():
    last = torch.ones(1, 2, 2, 2)
    anchor = torch.full_like(last, 20.)
    for split in (False, True):
        addition = torch.zeros_like(last, requires_grad=True)
        inject(last, anchor, addition, split).sum().backward()
        if split:
            assert torch.all(addition.grad > 0)
        else:
            assert torch.count_nonzero(addition.grad) == 0


def test_factorial_contrasts_use_correct_reference_and_candidate():
    outcomes = dict(last_shared=[False, False, True], cross_shared=[False, True, True],
                    last_split=[True, False, False], cross_split=[True, True, True])
    report = summarize_pairs(outcomes, outcomes['last_shared'], outcomes['last_shared'])
    assert report['contrasts']['cross_effect_with_split']['net'] == 2
    assert report['contrasts']['split_effect_with_cross']['net'] == 1
    assert report['interaction_net'] == 1
    with pytest.raises(ValueError, match='matched Boolean'):
        summarize_pairs({**outcomes, 'last_split': [True]}, [True], [True])


@pytest.mark.parametrize('stage', ['smoke', 'train'])
def test_aggregate_seals_complete_four_cell_study(tmp_path, stage):
    from types import SimpleNamespace

    from scripts import chapter3_injection as study

    code = {p: study.code_hash(study.ROOT / p) for p in study.SOURCES}
    outcomes = dict(last_shared=[False, False, True], cross_shared=[False, True, True],
                    last_split=[True, False, False], cross_split=[True, True, True])
    tags = [f'{ds}_{size}' for size in study.POLICY['eval_sizes']
            for ds in ('msls-val', 'pitts30k-val')]
    reference, warm = tmp_path / 'reference', tmp_path / 'warm'
    for folder in (reference / 'baseline', warm):
        folder.mkdir(parents=True)
        study.write(folder / 'contract.json', {})
        for tag in tags:
            study.write(folder / f'{tag}.json', dict(outcomes=[False, False, True], recall=[1/3, 1, 1, 1]))
        study.seal(folder)
    for arm, values in outcomes.items():
        folder = tmp_path / f'{stage}_{arm}'
        folder.mkdir()
        study.write(folder / 'contract.json', dict(
            arm=arm, policy=study.POLICY, code=code, schedule=[0],
            official_baseline_completed_sha256=study.sha(reference / 'baseline/completed.json'),
            warm_completed_sha256=study.sha(warm / 'completed.json')))
        study.write(folder / 'initial.json', dict(
            anchor_parameter_sha256='anchor', initial_parameter_sha256='init',
            complement_parameter_sha256='complement', trainable_parameters=8))
        study.write(folder / 'summary.json', dict(arm=arm, stage=stage, additional_updates=1,
                                                 checks={'toy': True}))
        for tag in tags:
            study.write(folder / f'{tag}.json', dict(outcomes=values, recall=[sum(values)/3, 1, 1, 1]))
        study.seal(folder)
    output = tmp_path / f'{stage}_aggregate'
    study.aggregate(SimpleNamespace(root=tmp_path, stage=stage, output=output,
                                     resume=False, reference=reference, warm_start=warm))
    study.verify(output)
    summary = study.read(output / 'summary.json')
    assert all(summary['checks'].values())
    if stage == 'smoke':
        assert summary['verdict'] == 'SMOKE_PASS_DISCARD_UPDATES'
    else:
        assert summary['verdict'] == 'BOTH_CONTRASTS_SCREEN_POSITIVE'
        assert set(summary['metrics']) == set(tags)
