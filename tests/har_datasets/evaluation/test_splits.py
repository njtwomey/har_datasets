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


def test_folds_are_data(dataset, windows, tmp_path):
    folds = splits.Folds.make(windows, "kfold-2")
    assert folds == splits.Folds.make(dataset, "kfold-2")  # from the dataset or its windows: the same folds
    assert splits.Folds.load(folds.save(tmp_path / "folds.json")) == folds
    a = folds.splits(windows)
    b = splits.get_splits(windows, "kfold-2")
    for (tr_a, te_a), (tr_b, te_b) in zip(a, b, strict=True):
        np.testing.assert_array_equal(te_a, te_b)
        np.testing.assert_array_equal(tr_a, tr_b)
    # a subject missing from these windows: its fold is skipped, the others keep their numbers
    loso = splits.Folds.make(dataset, "loso")
    fewer = windows[windows.subjects != "0"]
    indexed = loso.indexed_splits(fewer)
    assert [i for i, _ in indexed] == [1, 2, 3]
    with pytest.raises(KeyError):
        splits.Folds.make(windows, "predefined-nope")


def test_folds_test_each_subject_once(windows):
    with pytest.raises(ValueError, match="tested in folds 0 and 1"):
        splits.Folds(strategy="mine", test=[["0", "1"], ["1", "2"]])
    with pytest.raises(ValueError, match="twice in fold 0"):
        splits.Folds(strategy="mine", test=[["0", "0"]])
    with pytest.raises(ValueError, match="no test subjects"):
        splits.Folds(strategy="mine", test=[["0"], []])
    partial = splits.Folds(strategy="mine", test=[["0"], ["1"]])
    assert partial.untested(windows) == ["2", "3"]
    assert splits.Folds.make(windows, "loso").untested(windows) == []


def test_fit_evaluate_warns_about_subjects_never_tested(windows):
    from sklearn.dummy import DummyClassifier

    import har_datasets as hd

    partial = splits.Folds(strategy="mine", test=[["0"], ["1"]])
    with pytest.warns(UserWarning, match=r"2 subject\(s\) .* in no fold's test set"):
        ev = hd.fit_evaluate(windows, DummyClassifier(), features="statistical", strategy=partial)
    assert ev.report.pooled.overall.n_samples == int(np.isin(windows.subjects, ["0", "1"]).sum())
