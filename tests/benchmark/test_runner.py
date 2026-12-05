from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline

from benchmark.config import Suite
from benchmark.runner import run_suite
from har_datasets.core.component import Component
from har_datasets.features import StatisticalFeatures
from har_datasets.flows import Flow, Resample, Window


def test_run_suite(home, dataset, tmp_path):
    mine = Component.from_object(
        make_pipeline(StatisticalFeatures(), ExtraTreesClassifier(n_estimators=20)), name="my_extra_trees"
    )
    suite = Suite(
        name="t",
        datasets=["synthetic"],
        models=["logreg_ecdf", mine, "nope"],
        strategies=["kfold-2"],
        flow=Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1)),
    )
    assert Suite.model_validate_json(suite.model_dump_json()) == suite
    summary = run_suite(suite, tmp_path / "results")
    for label in ["logreg_ecdf", "my_extra_trees"]:
        row = summary[summary.model == label].iloc[0]
        assert row["accuracy_mean"] > 0.9
        assert (tmp_path / "results" / "t" / row["id"] / "results.json").exists()
    assert "Unknown model" in summary[summary.model == "nope"].iloc[0]["error"]
