from __future__ import annotations

import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline

from har_datasets.benchmark import Experiment, Suite, collect_summary, experiment_windows, run_suite
from har_datasets.benchmark.runner import feasible_strategy
from har_datasets.benchmark.suites import MODELS
from har_datasets.core.cache import Cache
from har_datasets.core.component import Component
from har_datasets.features import StatisticalFeatures
from har_datasets.flows import Flow, Resample, Select, Window

FLOW = Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1))


def test_windows_cache(home, dataset):
    exp = Experiment(dataset="synthetic", flow=FLOW)
    first = experiment_windows(exp)
    second = experiment_windows(exp, Cache())  # fresh memory: must come from disk
    assert (first.X == second.X).all()
    assert second.channels == first.channels and second.splits == first.splits
    assert second.fingerprint == first.fingerprint is not None
    assert len(list((home / "cache" / "flows" / "windows").glob("*.npz"))) == 1


def test_run_suite(home, dataset, tmp_path):
    mine = Component.from_object(
        make_pipeline(StatisticalFeatures(), ExtraTreesClassifier(n_estimators=20)), name="my_extra_trees"
    )
    suite = Suite(name="t", datasets=["synthetic"], models=["logreg_ecdf", mine, "nope"], strategies=["kfold-2"],
                  flow=FLOW)  # fmt: skip
    assert Suite.model_validate_json(suite.model_dump_json()) == suite
    summary = run_suite(suite, tmp_path / "results")
    for label in ["logreg_ecdf", "my_extra_trees"]:
        row = summary[summary.model == label].iloc[0]
        assert row["accuracy_mean"] > 0.9
        assert (row["n_subjects"], row["n_classes"], row["n_folds"]) == (4, 3, 2)
        assert row["n_windows"] == len(FLOW(dataset))
        assert (tmp_path / "results" / "t" / row["id"] / "results.json").exists()
    assert "Unknown model" in summary[summary.model == "nope"].iloc[0]["error"]


def _experiment_files(out):
    return {p.parent.name: p.stat().st_mtime_ns for p in out.glob("*/experiment.json")}


def test_summary_keeps_every_saved_experiment(home, dataset, tmp_path):
    suite = Suite(name="t", datasets=["synthetic"], models=["logreg_ecdf", "rf_statistical", "nope"],
                  strategies=["kfold-2"], flow=FLOW)  # fmt: skip
    out = tmp_path / "results"
    first = run_suite(suite, out)
    assert sorted(first.model) == ["logreg_ecdf", "nope", "rf_statistical"]
    saved = _experiment_files(out / "t")
    assert len(saved) == 2

    again = run_suite(suite.model_copy(update={"models": ["logreg_ecdf"]}), out, skip_existing=False)  # --rerun
    for summary in (again, pd.read_csv(out / "t" / "summary.csv")):
        assert sorted(summary.model) == ["logreg_ecdf", "nope", "rf_statistical"]
        assert "Unknown model" in summary.set_index("model").loc["nope", "error"]
    rerun = _experiment_files(out / "t")
    assert [k for k in saved if rerun[k] != saved[k]] == [first.set_index("model").loc["logreg_ecdf", "id"]]

    run_suite(suite.model_copy(update={"n_jobs": 2, "models": ["logreg_ecdf", "rf_statistical"]}), out)
    assert _experiment_files(out / "t") == rerun  # running in parallel is the same experiment: nothing recomputed


def test_results_under_an_older_id_count_once(home, dataset, tmp_path):
    suite = Suite(name="t", datasets=["synthetic"], models=["logreg_ecdf"], strategies=["kfold-2"], flow=FLOW)
    out = tmp_path / "results" / "t"
    (row,) = run_suite(suite, out.parent).itertuples()
    (out / row.id).rename(out / "synthetic__logreg_ecdf__kfold-2__0123abcd")  # as saved before the id changed
    assert collect_summary(out)["id"].tolist() == [row.id]
    assert run_suite(suite, out.parent)["id"].tolist() == [row.id]  # recomputed once, then listed once


def test_several_flows_with_suite_features(home, dataset, tmp_path):
    """The shape of the former basic_baselines script: flows x linear models on features computed once."""
    flows = {"wrist": Flow(steps=[Select(placements=["wrist_right"]), Resample(fs=25)], window=FLOW.window),
             "all": FLOW}  # fmt: skip
    suite = Suite(name="t", datasets=["synthetic"], models=[MODELS["logreg"]], flows=flows, features="statistical",
                  strategies=["kfold-2"])  # fmt: skip
    summary = run_suite(suite, tmp_path)
    assert summary["flow"].tolist() == ["all", "wrist"]
    assert (summary["accuracy_mean"] > 0.9).all()
    assert all("__logreg__" in i and i.startswith(("synthetic__all__", "synthetic__wrist__")) for i in summary.id)


def test_kfold_with_too_few_subjects_runs_as_loso(home, dataset, tmp_path, windows):
    assert feasible_strategy("kfold-3", windows) == "kfold-3"
    assert feasible_strategy("kfold-5", windows) == "loso"  # 4 subjects
    assert feasible_strategy("kfold", windows) == "loso"  # 5 folds by default
    assert feasible_strategy("predefined", windows) == "predefined"
    suite = Suite(name="t", datasets=["synthetic"], models=["logreg_ecdf"], strategies=["kfold-5"], flow=FLOW)
    (row,) = run_suite(suite, tmp_path).to_dict(orient="records")
    assert (row["strategy"], row["evaluated_as"], row["n_folds"]) == ("kfold-5", "loso", 4)
    assert "__kfold-5__" in row["id"]


@pytest.fixture
def saved(home, dataset, tmp_path):
    suite = Suite(name="t", datasets=["synthetic"], models=["logreg_ecdf"], strategies=["kfold-2"], flow=FLOW)
    run_suite(suite, tmp_path)
    return tmp_path / "t"


def test_unreadable_configurations_keep_their_directory_name(saved):
    import json

    (directory,) = (p for p in saved.iterdir() if p.is_dir())
    meta = json.loads((directory / "experiment.json").read_text())
    meta["experiment"]["model"] = {"class": "a.Model", "unknown_field": 1}
    meta["experiment"]["no_such_field"] = True
    (directory / "experiment.json").write_text(json.dumps(meta))
    (row,) = collect_summary(saved).to_dict(orient="records")
    assert row["id"] == directory.name and row["model"] == "a.Model"
