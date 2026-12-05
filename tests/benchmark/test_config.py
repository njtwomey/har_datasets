from __future__ import annotations

from benchmark.config import Experiment, Suite


def test_suite_expands_grid():
    suite = Suite(name="s", datasets=["a", "b"], models=["m1", "m2"], strategies=["loso", "kfold-3"])
    exps = suite.experiments()
    assert len(exps) == 8
    assert len({e.id for e in exps}) == 8
    assert Experiment.model_validate_json(exps[0].model_dump_json()) == exps[0]
