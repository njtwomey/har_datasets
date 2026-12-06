from __future__ import annotations

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

import har_datasets as hd  # noqa: E402
from har_datasets import viz  # noqa: E402
from har_datasets.evaluation.report import Stats  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def results(windows):
    folds = hd.Folds.make(windows, "kfold-2")
    forest = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=5, random_state=0), features="statistical",
                             strategy=folds)  # fmt: skip
    dummy = hd.fit_evaluate(windows, DummyClassifier(strategy="stratified", random_state=0), features="statistical",
                            strategy=folds)  # fmt: skip
    return {"forest": forest, "dummy": dummy}


def _ends(results, metric):
    return [s.mean + (s.std or 0.0) for s in (r.report.across_folds[metric] for r in results.values())]


def test_comparison_shows_unbounded_metrics_whole(results):
    ends = _ends(results, "log_loss")
    assert max(ends) > 1.5  # the stratified dummy's log loss is far above 1
    ax = viz.plot_comparison(results, "log_loss")
    lo, hi = ax.get_xlim()
    assert lo == 0
    assert hi > max(ends)


def test_comparison_caps_metrics_in_the_unit_interval(results):
    ax = viz.plot_comparison(results, "f1_macro")
    assert ax.get_xlim() == pytest.approx((0, min(1.12, max(_ends(results, "f1_macro")) + 0.15)))


def test_comparison_shows_negative_values(results):
    worse = results["dummy"].report
    kappa = Stats(mean=-0.3, std=0.1, min=-0.4, max=-0.2, median=-0.3, n=2)
    report = worse.model_copy(update={"across_folds": {**worse.across_folds, "cohen_kappa": kappa}})
    ax = viz.plot_comparison({"forest": results["forest"], "worse": report}, "cohen_kappa")
    lo, hi = ax.get_xlim()
    assert lo < -0.4
    assert hi > results["forest"].report.across_folds["cohen_kappa"].mean
    assert np.isclose([p.get_width() for p in ax.patches][1], -0.3)
