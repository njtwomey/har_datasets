from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.evaluation import fold_features
from har_datasets.features.compute import compute_features
from har_datasets.flows import Flow, Window


class _Projection(TransformerMixin, BaseEstimator):
    """A learned extractor that is quick to fit: per-channel energy, then a projection fitted to the windows.

    It records how many windows it was fitted on, so tests can see what reached ``fit``.
    """

    def __init__(self, n_components=12, fs=None):
        self.n_components = n_components
        self.fs = fs

    def _energy(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.hstack([X.mean(2), X.std(2)])

    def fit(self, X, y=None):
        E = self._energy(X)
        self.mean_ = E.mean(0)
        self.components_ = np.random.default_rng(len(X)).normal(size=(E.shape[1], self.n_components))
        self.n_fitted_ = len(X)
        return self

    def transform(self, X):
        return (self._energy(X) - self.mean_) @ self.components_

    def get_feature_names_out(self, input_features=None):
        return np.array([f"p{k}" for k in range(self.n_components)])


def _extractor(fs):
    return _Projection(fs=fs)


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))


def test_fitted_per_fold_on_training_subjects_only(windows):
    """Fold k's extractor sees fold k's training windows only."""
    folds = hd.Folds.make(windows, "kfold-2")
    sc = hd.fit_features(windows, _extractor(windows.fs), folds)
    assert set(sc.extractors) == {0, 1}
    for fold, test in enumerate(folds.test):
        assert not set(sc.train_subjects[fold]) & set(test)
        assert sorted(sc.train_subjects[fold] + test) == sorted(set(windows.subjects.tolist()))
    assert sc.extractor(0) is not sc.extractor(1)
    assert sc.matrix(0, windows).shape == (len(windows), 12)

    result = hd.fit_evaluate(windows, _model(), features=sc)  # strategy defaults to the features' folds
    assert result.fold_subjects == folds
    assert result.report.across_folds["accuracy"].mean > 0.5


def test_refuses_other_folds_windows_and_splits(windows):
    sc = hd.fit_features(windows, _extractor(windows.fs), "kfold-2")
    with pytest.raises(ValueError, match="different folds"):
        hd.fit_evaluate(windows, _model(), features=sc, strategy="loso")
    with pytest.raises(ValueError, match="other windows"):
        hd.fit_evaluate(windows[: len(windows) - 1], _model(), features=sc)
    with pytest.raises(ValueError, match="explicit splits"):
        hd.fit_evaluate(windows, _model(), features=sc, strategy=sc.folds.splits(windows))
    assert hd.fit_evaluate(windows, _model(), features=sc, strategy=hd.Folds.make(windows, "kfold-2")).report


def test_with_columns_and_cache(dataset, tmp_path):
    w = Flow(window=Window(size=2.0, step=1.0))(dataset)
    cache = hd.Cache(tmp_path / "cache", models=True)
    sc = hd.fit_features(w, _extractor(w.fs), "kfold-2", cache=cache)
    assert sc.from_cache == () and sc.key is not None
    again = hd.fit_features(w, _extractor(w.fs), "kfold-2", cache=cache)
    assert again.from_cache == (0, 1)
    np.testing.assert_allclose(again.matrix(1, w), sc.matrix(1, w))

    F, names = compute_features(w, "statistical")
    both = sc.with_columns(F, names)
    assert both.matrix(0, w).shape == (len(w), 12 + len(names))
    assert both.names[12:] == names and both.key != sc.key
    with pytest.raises(ValueError, match="matrix"):
        sc.with_columns(F[:-1], names)
    a = hd.fit_evaluate(w, _model(), features=both, cache=cache)
    b = hd.fit_evaluate(w, _model(), features=both, cache=cache)  # classifier folds now loaded
    assert [f.model_key for f in a.report.folds] == [f.model_key for f in b.report.folds]
    assert all(f.model_key for f in a.report.folds)


def test_one_extractor_per_scale(dataset):
    from har_datasets.transforms import make_multiscale_windows

    w = make_multiscale_windows(dataset, 1.0, [1, 4])
    sc = hd.fit_features(w, {"1s": _extractor(w.fs), "4s": _extractor(w.fs)}, "kfold-2")
    assert sc.names[0].startswith("1s/") and sc.names[-1].startswith("4s/") and len(sc.names) == 24
    assert set(sc.extractor(0)) == {"1s", "4s"}
    assert sc.matrix(1, w).shape == (len(w), 24)
    assert hd.fit_evaluate(w, _model(), features=sc).report.across_folds["accuracy"].mean > 0.5
    with pytest.raises(KeyError):
        hd.fit_features(w, {"9s": _extractor(w.fs)}, "kfold-2")


def test_unlabelled_windows_are_left_out(dataset):
    w = dataset.window(2.0, 1.0, keep_unlabelled=True)
    labelled = w.labelled()
    sc = hd.fit_features(w, _extractor(w.fs), "kfold-2")
    assert sc.matrix(0, w).shape == (len(labelled), 12)
    for fold, train in enumerate(sc.folds.splits(labelled)):
        assert sc.extractor(fold).n_fitted_ == len(train[0])
    assert hd.fit_evaluate(w, _model(), features=sc).report.pooled.overall.n_samples == len(labelled)


def test_fold_matrices_are_float32_and_not_kept(windows):
    """A matrix per fold would hold folds times the data: each is computed when asked, in float32."""
    sc = hd.fit_features(windows, _extractor(windows.fs), "kfold-2")
    calls = []
    extractor = sc.extractor(0)
    original = extractor.transform
    extractor.transform = lambda X: (calls.append(len(X)), original(X))[1]
    first, second = sc.matrix(0, windows), sc.matrix(0, windows)
    assert first.dtype == second.dtype == np.float32 and calls == [len(windows)] * 2
    np.testing.assert_array_equal(first, second)
    assert not any(isinstance(v, dict) and v for k, v in vars(sc).items() if "memo" in k)
    np.testing.assert_allclose(first, original(windows.X).astype(np.float32))


def test_fold_input_computes_the_matrix_where_it_is_sent(windows):
    import pickle

    F, names = compute_features(windows, "statistical")
    sc = hd.fit_features(windows, _extractor(windows.fs), "kfold-2").with_columns(F, names)
    item = sc.fold_input(1, windows)
    assert item.extractor is sc.extractor(1) and item.X is windows.X and item.extra.dtype == np.float32
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(item)).matrix(), sc.matrix(1, windows))


def _renamed(windows, dataset, subjects):
    return replace(windows, dataset=dataset, subjects=np.asarray(subjects))


@pytest.mark.parametrize(("target", "pooled"), [("recorded", "relabelled"), ("relabelled", "recorded")])
def test_pretraining_leaves_out_test_subjects_under_every_name(windows, target, pooled, monkeypatch):
    """The same recordings under another dataset's name (flows.SAME_RECORDINGS) are left out too."""
    from har_datasets.flows import pool

    monkeypatch.setitem(pool.SAME_RECORDINGS, "relabelled", "recorded")  # no built-in dataset re-labels another
    w = _renamed(windows, target, windows.subjects)
    names = np.array([f"{pooled}:{s}" for s in windows.subjects])
    names[windows.subjects == "3"] = "other:3"  # another dataset's subject "3": not the same person
    pretrain = _renamed(windows, "pool", names)
    with pytest.warns(UserWarning, match=r"test subject\(s\) \['3'\]"):  # "other:3" is not this subject 3
        sc = hd.fit_features(w, _extractor(w.fs), "kfold-2", pretrain=pretrain)
    for fold, test in enumerate(sc.folds.test):
        excluded = {f"{pooled}:{s}" for s in test}
        assert not excluded & set(sc.train_subjects[fold])
        expected = int((~np.isin(names, sorted(excluded))).sum())
        assert sc.extractor(fold).n_fitted_ == expected


def test_pretraining_warns_when_a_test_subject_has_no_windows_there(windows):
    names = np.array([f"synthetic:{s}" for s in windows.subjects])
    names[windows.subjects == "0"] = "renamed:0"  # subject 0 under a name nothing matches
    pretrain = _renamed(windows, "pool", names)
    with pytest.warns(UserWarning, match=r"no pretraining windows belong to test subject\(s\) \['0'\]"):
        hd.fit_features(windows, _extractor(windows.fs), "loso", pretrain=pretrain)
    unrelated = _renamed(windows, "pool", np.array([f"other:{s}" for s in windows.subjects]))
    rows = fold_features._pretrain_rows(windows, unrelated, np.flatnonzero(windows.subjects == "0"), 0)
    assert len(rows) == len(windows)  # nothing of this dataset in the pool: nothing to leave out, no warning
