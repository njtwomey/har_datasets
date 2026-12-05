from __future__ import annotations

import numpy as np
import pytest

from har_datasets.evaluation import splits


def test_loso(windows):
    folds = splits.loso(windows)
    assert len(folds) == 4
    for train, test in folds:
        assert len(np.unique(windows.subjects[test])) == 1
        assert not set(windows.subjects[train]) & set(windows.subjects[test])
    assert sorted(np.concatenate([t for _, t in folds])) == list(range(len(windows)))


def test_kfold_and_predefined(windows):
    folds = splits.get_splits(windows, "kfold-2")
    assert len(folds) == 2
    ((train, test),) = splits.get_splits(windows, "predefined")
    assert set(windows.subjects[test]) == {"3"}
    with pytest.raises(ValueError):
        splits.get_splits(windows, "bogus")
    with pytest.raises(ValueError):
        splits.subject_kfold(windows, n_splits=10)


def test_sklearn_compatible_splits(windows):
    from sklearn.model_selection import cross_val_score

    from har_datasets.models import build_model

    scores = cross_val_score(build_model("logreg_ecdf"), windows.X, windows.y, cv=splits.loso(windows))
    assert scores.mean() > 0.9
