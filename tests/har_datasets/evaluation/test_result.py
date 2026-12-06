from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from har_datasets.evaluation.report import FoldReport
from har_datasets.evaluation.result import (
    WindowTable,
    finite,
    fold_report,
    from_folds,
    predict,
    probability_matrix,
)


def test_window_table_holds_small_arrays_only(windows):
    table = WindowTable.of(windows, rows=np.arange(len(windows)) + 100, sequences=True)
    assert table.sequences is not None and table.index[0] == 100
    assert not any(isinstance(v, np.ndarray) and v.ndim > 2 for v in vars(table).values())  # no signals
    frame = table.frame(np.array([2, 0]), np.array(["x", "y"]), np.array([[0.2, 0.8], [1.0, 0.0]]), ["x", "y"], 3)
    assert frame.columns.tolist() == [
        "fold", "index", "subject", "session", "start", "y_true", "y_pred", "proba__x", "proba__y"
    ]  # fmt: skip
    assert frame["index"].tolist() == [102, 100] and frame["fold"].tolist() == [3, 3]
    assert frame["y_true"].tolist() == [windows.y[2], windows.y[0]]
    np.testing.assert_array_equal(probability_matrix(frame, ["y", "x"]), [[0.8, 0.2], [0.0, 1.0]])
    assert probability_matrix(frame, ["x", "z"]) is None
    assert WindowTable.of(windows).sequences is None


def test_finite():
    P = np.array([[0.5, 0.5]])
    assert finite(P) is P and finite(None) is None and finite(np.array([[np.nan, 1.0]])) is None


def test_predict_aligns_probabilities_to_the_classes():
    X, y = np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([1, 1, 3, 3])
    model = LogisticRegression().fit(X, y)
    labels, proba = predict(model, X, ["1", "2", "3"])
    assert labels.dtype.kind == "U" and labels.tolist() == ["1", "1", "3", "3"]
    np.testing.assert_allclose(proba[:, [0, 2]], model.predict_proba(X))
    assert not proba[:, 1].any()  # a class it never saw


def test_one_fold_is_its_own_pooled_result(windows):
    frame = WindowTable.of(windows).frame(np.arange(len(windows)), windows.y, None, sorted(set(windows.y)), 0)
    classes = sorted(set(windows.y.tolist()))
    report = fold_report(frame, classes)
    fold = FoldReport(fold=0, train_subjects=["a"], test_subjects=["b"], n_train=1, n_test=len(windows),
                      fit_seconds=0.0, predict_seconds=0.0, report=report)  # fmt: skip
    ev = from_folds("holdout", classes, [(fold, frame)])
    assert ev.predictions is frame and ev.report.pooled == report
    two = from_folds("kfold-2", classes, [(fold, frame), (fold.model_copy(update={"fold": 1}), frame)])
    assert len(two.predictions) == 2 * len(frame) and two.report.pooled.overall.accuracy == 1.0


def test_non_finite_probabilities_warn(windows):
    classes = sorted(set(windows.y.tolist()))
    proba = np.full((len(windows), len(classes)), 1 / len(classes))
    proba[3] = np.nan
    frame = WindowTable.of(windows).frame(np.arange(len(windows)), windows.y, proba, classes, 0)
    fold = FoldReport(fold=0, train_subjects=[], test_subjects=[], n_train=0, n_test=len(windows), fit_seconds=0.0,
                      predict_seconds=0.0, report=fold_report(frame, classes))  # fmt: skip
    with pytest.warns(UserWarning, match="non-finite probabilities .* for 1 of"):
        from_folds("holdout", classes, [(fold, frame)])
