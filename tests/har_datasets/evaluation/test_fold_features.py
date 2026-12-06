from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.features import SparseCodingFeatures
from har_datasets.features.compute import compute_features
from har_datasets.flows import Flow, Window


def _extractor(fs):
    return SparseCodingFeatures(n_atoms=6, patch=0.2, stride=0.1, fs=fs, max_patches=500, max_iter=2)


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))


def test_fitted_per_fold_on_training_subjects_only(windows):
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
