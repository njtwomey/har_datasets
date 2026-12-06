from __future__ import annotations

import pytest

from har_datasets.benchmark import FLOWS, MODELS, SUITES, benchmark_flow, get_suite
from har_datasets.datasets.registry import list_datasets
from har_datasets.flows import get_flow
from har_datasets.models import build_model


def test_every_suite_expands():
    for name, suite in SUITES.items():
        assert suite.name == name
        assert suite.description
        exps = suite.experiments()
        assert exps and len({e.id for e in exps}) == len(exps)


def test_linear_suite_replaces_the_baselines_script():
    """What scripts/basic_baselines.py ran: two linear models on hand-crafted features, three flows, every dataset."""
    suite = get_suite("linear")
    assert set(suite.datasets) == set(list_datasets()) - {"synthetic"}
    assert list(suite.flows) == ["acc_only", "acc_magnitude", "acc_gyro"]
    assert [m.label for m in suite.models if not isinstance(m, str)] == ["logreg", "sgd"]
    assert suite.features == "hand_crafted" and suite.strategies == ["kfold-5"]
    realdisp = [e for e in suite.experiments() if e.dataset == "realdisp"]
    assert all(e.flow.steps[0].kind == "filter" for e in realdisp)  # the ideal placement only


def test_flows_by_name():
    assert benchmark_flow("acc_gyro") is FLOWS["acc_gyro"]
    assert benchmark_flow("body_gravity") == get_flow("body_gravity")  # the package's named flows too
    with pytest.raises(KeyError, match="Unknown flow"):
        benchmark_flow("nope")
    with pytest.raises(KeyError, match="Unknown suite"):
        get_suite("nope")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_build(name):
    model = build_model(MODELS[name], seed=3)
    assert model.steps[0][0] == "scale"
    assert model.steps[1][1].random_state == 3
