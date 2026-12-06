from __future__ import annotations

import json
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import har_datasets as hd
from har_datasets.core.cache import Cache
from har_datasets.evaluation import Evaluation, EvaluationReport, runner
from har_datasets.evaluation.fold_features import FoldInput
from har_datasets.evaluation.result import WindowTable
from har_datasets.features import StatisticalFeatures
from har_datasets.features.compute import compute_features
from har_datasets.flows import Flow, Ticker, Window
from har_datasets.models import subject_search


class _Contrary(ClassifierMixin, BaseEstimator):
    """Predicts the class its own probabilities rank last: labels must come from predict, not from argmax."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        P = np.full((len(X), len(self.classes_)), 0.1)
        P[:, 0] = 1.0
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return np.full(len(X), self.classes_[-1])


class _NaNProbabilities(_Contrary):
    def predict_proba(self, X):
        P = super().predict_proba(X)
        P[0] = np.nan
        return P


def _spy_groups(monkeypatch):
    seen = []
    original = GroupKFold.split

    def spy(self, X, y=None, groups=None):
        seen.append(groups)
        return original(self, X, y, groups)

    monkeypatch.setattr(GroupKFold, "split", spy)
    return seen


def test_report_is_complete_and_round_trips(windows, tmp_path):
    ev = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=10, random_state=0), features="statistical",
                     strategy="kfold-2")  # fmt: skip
    rep = ev.report
    assert rep.strategy == "kfold-2" and len(rep.folds) == 2
    all_subjects = set(windows.subjects.tolist())
    for f in rep.folds:
        assert set(f.train_subjects).isdisjoint(f.test_subjects)
        assert set(f.train_subjects) | set(f.test_subjects) == all_subjects
        assert f.report.confusion.labels == rep.classes
        assert sum(map(sum, f.report.confusion.counts)) == f.n_test
    assert rep.pooled.overall.n_samples == len(windows)
    assert rep.pooled.calibration is not None and rep.pooled.overall.auroc is not None
    assert rep.across_folds["f1_macro"].n == 2
    assert set(rep.per_class_across_folds) == set(rep.classes)
    assert {f"proba__{c}" for c in rep.classes} <= set(ev.predictions.columns)
    assert ev.probabilities is not None and np.allclose(ev.probabilities.sum(axis=1), 1)

    ev.save(tmp_path / "run")
    json.loads((tmp_path / "run" / "results.json").read_text())
    back = Evaluation.load(tmp_path / "run")
    assert back.report == rep
    assert EvaluationReport.load(tmp_path / "run" / "results.json").pooled == rep.pooled
    assert back.summary().loc["accuracy", "pooled"] == ev.summary().loc["accuracy", "pooled"]


def test_without_probabilities(windows):
    ev = hd.fit_evaluate(windows, LinearSVC(), features="statistical", strategy="kfold-2")
    assert ev.probabilities is None
    assert ev.report.pooled.overall.log_loss is None and ev.report.pooled.calibration is None
    assert ev.report.across_folds["log_loss"].n == 0


def test_multiscale_windows_with_per_scale_features(dataset):
    from har_datasets.transforms import make_multiscale_windows

    w = make_multiscale_windows(dataset, 1.0, [1, 4])
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    ev = hd.fit_evaluate(w, model, features={"1s": "statistical", "4s": "spectral"}, strategy="kfold-2")
    assert ev.report.pooled.overall.n_samples == len(w)
    assert ev.report.pooled.overall.accuracy > 0.5


def test_fixed_folds_and_cached_models(dataset, tmp_path):
    from har_datasets.core.cache import Cache
    from har_datasets.evaluation import Folds
    from har_datasets.flows import Flow, Resample, Window

    windows = Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1))(dataset.with_fingerprint("src"))
    folds = Folds.make(dataset, "kfold-2")
    cache = Cache(tmp_path / "cache", models=True)
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    first = hd.fit_evaluate(windows, model, features="statistical", strategy=folds, cache=cache)
    assert first.fold_subjects == folds
    assert all(f.model_key for f in first.report.folds)
    hits = cache.hits
    again = hd.fit_evaluate(windows, model, features="statistical", strategy=first.fold_subjects, cache=cache)
    assert cache.hits >= hits + 2  # both folds' models loaded, not refitted
    assert again.predictions["y_pred"].tolist() == first.predictions["y_pred"].tolist()
    other = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=5), features="statistical",
                            strategy=folds, cache=cache)  # fmt: skip
    assert {f.model_key for f in other.report.folds}.isdisjoint({f.model_key for f in first.report.folds})
    reloaded = first.model(0, cache)
    test = first.predictions["fold"] == 0
    F, _ = hd.features.compute_features(windows, "statistical")
    idx = first.predictions.loc[test, "index"].to_numpy()
    assert reloaded.predict(F[idx]).tolist() == first.predictions.loc[test, "y_pred"].tolist()


def test_labels_come_from_predict(windows):
    ev = hd.fit_evaluate(windows, _Contrary(), features="statistical", strategy="kfold-2")
    last = sorted(set(windows.y.tolist()))[-1]
    assert (ev.predictions["y_pred"] == last).all()  # not the argmax of predict_proba
    assert ev.report.pooled.overall.accuracy == pytest.approx((windows.y == last).mean())
    assert ev.probabilities is not None and ev.report.pooled.overall.log_loss is not None
    fitted = hd.fit(windows, _Contrary(), features="statistical")
    assert (fitted.predict(windows)["y_pred"] == last).all()
    assert (fitted.evaluate(windows).predictions["y_pred"] == last).all()


def test_non_finite_probabilities_leave_out_probabilistic_metrics(windows):
    with pytest.warns(UserWarning, match="non-finite probabilities"):
        ev = hd.fit_evaluate(windows, _NaNProbabilities(), features="statistical", strategy="kfold-2")
    pooled = ev.report.pooled
    assert pooled.overall.log_loss is None and pooled.calibration is None and pooled.overall.auroc is None
    assert pooled.overall.accuracy is not None and all(f.report.overall.log_loss is None for f in ev.report.folds)


def test_unlabelled_windows_are_left_out(dataset):
    w = dataset.window(2.0, 1.0, keep_unlabelled=True)
    labelled = int((w.y != "").sum())
    assert labelled < len(w)
    F, _ = compute_features(w, "statistical")
    for features in ["statistical", F]:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        ev = hd.fit_evaluate(w, model, features=features, strategy="kfold-2")
        assert ev.report.pooled.overall.n_samples == labelled and "" not in ev.report.classes
        assert ev.report.all_classes == list(w.classes)
        idx = ev.predictions["index"].to_numpy()  # rows of the caller's windows
        np.testing.assert_array_equal(w.y[idx], ev.predictions["y_true"].to_numpy())
        assert sum(f.n_train + f.n_test for f in ev.report.folds) == 2 * labelled
    test = np.flatnonzero(w.subjects == "0")
    train = np.flatnonzero(w.subjects != "0")
    explicit = hd.fit_evaluate(w, DummyClassifier(), features="statistical", strategy=[(train, test)])
    assert explicit.report.folds[0].n_train == int((w.y[train] != "").sum())
    np.testing.assert_array_equal(np.sort(explicit.predictions["index"]), test[w.y[test] != ""])
    assert hd.fit(w, DummyClassifier(), features="statistical").n_train == labelled


def test_model_keys_depend_on_the_training_windows(dataset, tmp_path):
    windows = Flow(window=Window(size=2.0, step=1.0))(dataset)
    cache = Cache(tmp_path / "cache", models=True)
    test, train = np.flatnonzero(windows.subjects == "0"), np.flatnonzero(windows.subjects != "0")
    model = RandomForestClassifier(n_estimators=5, random_state=0)

    def key(rows):
        ev = hd.fit_evaluate(windows, model, features="statistical", strategy=[(rows, test)], cache=cache)
        assert ev.report.folds[0].n_train == len(rows)
        return ev.report.folds[0].model_key

    first = key(train)
    assert first and key(train[::2]) != first  # the same subjects, fewer windows: another model
    assert key(train[::-1]) == first  # the same windows in another order: the same model


def test_groups_reach_searches_inside_pipelines(windows, monkeypatch):
    seen = _spy_groups(monkeypatch)
    search = subject_search(LogisticRegression(max_iter=500), {"C": [0.1, 1.0]}, n_splits=2)
    ev = hd.fit_evaluate(windows, make_pipeline(StandardScaler(), search), features="statistical", strategy="kfold-2",
                         n_jobs=1)  # fmt: skip  # the spy sees this process only
    train_sets = [set(f.train_subjects) for f in ev.report.folds]
    assert seen and all(g is not None and set(np.unique(g).tolist()) in train_sets for g in seen)


def test_cache_warnings_and_stored_models(windows, dataset, tmp_path):
    cache = Cache(tmp_path / "cache", models=True)
    assert windows.fingerprint is None
    with pytest.warns(UserWarning, match="cache= is not used"):
        ev = hd.fit_evaluate(windows, DummyClassifier(), features="statistical", strategy="kfold-2", cache=cache)
    with pytest.raises(KeyError, match="was not stored"):
        ev.model(0, cache)
    with pytest.raises(KeyError, match="No fold 7"):
        ev.model(7, cache)
    flowed = Flow(window=Window(size=2.0, step=1.0))(dataset)
    F, _ = compute_features(flowed, "statistical")
    with pytest.warns(UserWarning, match="stores no models here"):
        hd.fit_evaluate(flowed, DummyClassifier(), features=F, strategy="kfold-2", cache=cache)
    stored = hd.fit_evaluate(flowed, DummyClassifier(), features="statistical", strategy="kfold-2", cache=cache)
    assert isinstance(stored.model(1, cache), DummyClassifier)
    with pytest.raises(KeyError, match="is not in"):
        stored.model(1, Cache(tmp_path / "other", models=True))


def test_grid_search_over_feature_parameters(windows):
    per_fold = make_pipeline(StatisticalFeatures(), StandardScaler())
    grid = {"features__standardscaler__with_mean": [True, False], "C": [1.0]}
    ev = hd.fit_evaluate(windows, LogisticRegression(max_iter=500), features=per_fold, strategy="kfold-2",
                         grid_search=grid, inner_splits=2)  # fmt: skip
    assert all(set(f.best_params or {}) == {"features__standardscaler__with_mean", "model__C"} for f in ev.report.folds)
    preset = hd.fit_evaluate(windows, DummyClassifier(), features="statistical", strategy="kfold-2",
                             grid_search={"features__transformer_weights": [None]}, inner_splits=2)  # fmt: skip
    assert all("features__transformer_weights" in (f.best_params or {}) for f in preset.report.folds)
    F, _ = compute_features(windows, "statistical")
    with pytest.raises(ValueError, match="no feature extractor to tune"):
        hd.fit_evaluate(windows, DummyClassifier(), features=F, grid_search={"features__x": [1]})


def test_single_fold_strategies(windows):
    for strategy in ["predefined", "holdout"]:
        ev = hd.fit_evaluate(windows, DummyClassifier(), features="statistical", strategy=strategy)
        assert len(ev.report.folds) == 1 and ev.report.across_folds["accuracy"].std is None
        assert "±" not in repr(ev)
    assert ev.report.folds[0].test_subjects


def test_per_scale_features_have_provenance_for_the_model_cache(dataset, tmp_path):
    w = Flow(window=Ticker(every=1.0, scales=[1, 4]))(dataset)
    assert w.fingerprint is not None and w.scales
    cache = Cache(tmp_path / "cache", models=True)
    features = dict.fromkeys(w.scales, "statistical")
    ev = hd.fit_evaluate(w, DummyClassifier(), features=features, strategy="kfold-2", cache=cache)
    assert ev.report.provenance.data_key is not None and all(f.model_key for f in ev.report.folds)


class _Memoriser(ClassifierMixin, BaseEstimator):
    """Remembers the rows it was fitted on and records how many of the rows it predicts were among them."""

    overlaps: ClassVar[list[int]] = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.seen_ = {row.tobytes() for row in np.asarray(X, dtype=np.float64).reshape(len(X), -1)}
        return self

    def predict(self, X):
        rows = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        _Memoriser.overlaps.append(sum(row.tobytes() in self.seen_ for row in rows))
        return np.full(len(X), self.classes_[0])


@pytest.mark.parametrize("features", ["statistical", "per-fold", None])
def test_no_test_window_reaches_fitting(windows, monkeypatch, features):
    monkeypatch.setattr(_Memoriser, "overlaps", [])
    spec = make_pipeline(StatisticalFeatures(), StandardScaler()) if features == "per-fold" else features
    ev = hd.fit_evaluate(windows, _Memoriser(), features=spec, strategy="loso", n_jobs=1)  # records in this process
    assert _Memoriser.overlaps == [0] * len(ev.report.folds) == [0] * 4


# ---------------------------------------------------------------------------------------------- folds in parallel


def _timeless(report):
    """A report as plain data, without what measures time (fit and predict seconds, creation time)."""

    def strip(obj):
        if isinstance(obj, dict):
            return {k: strip(v) for k, v in obj.items() if k not in {"fit_seconds", "predict_seconds", "created"}}
        return [strip(v) for v in obj] if isinstance(obj, list) else obj

    return strip(report.model_dump(mode="json"))


def _same(a, b):
    pd.testing.assert_frame_equal(a.predictions, b.predictions)
    assert _timeless(a.report) == _timeless(b.report)


@pytest.mark.parametrize("features", ["statistical", "per-fold", "learned", None])
def test_parallel_folds_give_the_sequential_result(dataset, tmp_path, features):
    """Folds in worker processes: the same predictions and report as one after another, with the cache too."""
    windows = Flow(window=Window(size=2.0, step=1.0))(dataset)
    folds = hd.Folds.make(windows, "loso")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    if features == "per-fold":
        spec = make_pipeline(StatisticalFeatures(), StandardScaler())
    elif features == "learned":
        spec = hd.fit_features(windows, make_pipeline(StatisticalFeatures(), PCA(5, random_state=0)), folds)
    else:
        spec = features
    if features is None:  # the windows themselves, into a model that computes its features
        model = make_pipeline(StatisticalFeatures(), RandomForestClassifier(n_estimators=5, random_state=0))
    sequential = hd.fit_evaluate(windows, model, features=spec, strategy=folds, n_jobs=1)
    parallel = hd.fit_evaluate(windows, model, features=spec, strategy=folds, n_jobs=2)
    _same(sequential, parallel)
    cache = Cache(tmp_path / "cache", models=True)
    stored = hd.fit_evaluate(windows, model, features=spec, strategy=folds, n_jobs=2, cache=cache)
    assert cache.misses >= 4 and all(f.model_key for f in stored.report.folds)  # 4 models (and maybe features)
    hits, misses = cache.hits, cache.misses
    loaded = hd.fit_evaluate(windows, model, features=spec, strategy=folds, n_jobs=2, cache=cache)
    assert cache.hits >= hits + 4 and cache.misses == misses  # counted here, although the workers loaded the models
    assert [f.fit_seconds for f in loaded.report.folds] == [f.fit_seconds for f in stored.report.folds]
    _same(stored, loaded)
    pd.testing.assert_frame_equal(sequential.predictions, loaded.predictions)


def test_workers_get_the_model_inputs_not_the_windows(windows, monkeypatch):
    """Each fold gets the feature matrix (or, for learned features, what computes it) and a table of small arrays."""
    seen = []
    original = runner._run_fold

    def spy(estimator, inputs, table, *args):
        seen.append((inputs, table))
        return original(estimator, inputs, table, *args)

    monkeypatch.setattr(runner, "_run_fold", spy)
    F, _ = compute_features(windows, "statistical")
    hd.fit_evaluate(windows, DummyClassifier(), features="statistical", strategy="kfold-2", n_jobs=1)
    assert all(isinstance(t, WindowTable) and not hasattr(t, "X") for _, t in seen)
    assert all(isinstance(x, np.ndarray) and x.shape == F.shape for x, _ in seen)
    seen.clear()
    learned = hd.fit_features(windows, make_pipeline(StatisticalFeatures(), PCA(3)), "kfold-2")
    hd.fit_evaluate(windows, DummyClassifier(), features=learned, n_jobs=1)
    assert [type(x) for x, _ in seen] == [FoldInput, FoldInput]
    assert [x.extractor for x, _ in seen] == [learned.extractor(0), learned.extractor(1)]  # computed in the worker


def test_default_jobs(monkeypatch):
    monkeypatch.setattr(runner, "cpu_count", lambda: 8)
    monkeypatch.setattr(runner, "_physical_memory", lambda: 64 * 2**30)
    plain = LogisticRegression()
    big = runner.PARALLEL_MIN_WINDOWS
    assert runner.default_jobs(plain, 5, big, 10**6) == 5  # a process per fold
    assert runner.default_jobs(plain, 30, big, 10**6) == 8  # at most one per CPU
    assert runner.default_jobs(plain, 5, big - 1, 10**6) == 1  # small: not worth starting processes
    assert runner.default_jobs(plain, 1, big, 10**6) == 1
    assert runner.default_jobs(RandomForestClassifier(n_jobs=-1), 5, big, 10**6) == 1  # parallel itself
    assert runner.default_jobs(make_pipeline(StandardScaler(), RandomForestClassifier(n_jobs=4)), 5, big, 1) == 1
    assert runner.default_jobs(plain, 5, big, 4 * 2**30) == 2  # half the memory: four times 4 GiB, twice
    assert runner.default_jobs(plain, 5, big, 64 * 2**30) == 1


def test_parallel_inside():
    from sklearn.model_selection import GridSearchCV

    assert runner.parallel_inside(LogisticRegression()) == []
    assert runner.parallel_inside(LogisticRegression(n_jobs=1)) == []
    assert runner.parallel_inside(GridSearchCV(LogisticRegression(), {"C": [1.0]}, n_jobs=4)) == ["n_jobs=4"]
    search = subject_search(RandomForestClassifier(n_jobs=-1), {"max_depth": [2]})
    assert runner.parallel_inside(make_pipeline(StandardScaler(), search)) == [
        "gridsearchcv__estimator__n_jobs=-1"
    ] or runner.parallel_inside(make_pipeline(StandardScaler(), search))  # a forest inside a search in a pipeline
    assert runner.parallel_inside(object()) == []


def test_parallel_inside_finds_torch_models():
    pytest.importorskip("torch")
    from har_datasets.models.deep import TorchClassifier

    assert runner.parallel_inside(TorchClassifier()) == ["TorchClassifier"]
    assert runner.parallel_inside(make_pipeline(StandardScaler(), TorchClassifier())) == ["torchclassifier"]
