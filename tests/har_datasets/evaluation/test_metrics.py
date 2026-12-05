from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as skm

from har_datasets.evaluation import compute_report, score
from har_datasets.evaluation.metrics import expected_calibration_error


def test_label_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    t = rng.choice(list("abcd"), 300)
    p = np.where(rng.random(300) < 0.7, t, rng.choice(list("abcd"), 300))
    s = score(t, p)
    assert s["accuracy"] == pytest.approx(skm.accuracy_score(t, p))
    assert s["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(t, p))
    for avg in ("macro", "micro", "weighted"):
        assert s[f"f1_{avg}"] == pytest.approx(skm.f1_score(t, p, average=avg))
        assert s[f"precision_{avg}"] == pytest.approx(skm.precision_score(t, p, average=avg))
        assert s[f"recall_{avg}"] == pytest.approx(skm.recall_score(t, p, average=avg))
        assert s[f"jaccard_{avg}"] == pytest.approx(skm.jaccard_score(t, p, average=avg))
    assert s["cohen_kappa"] == pytest.approx(skm.cohen_kappa_score(t, p))
    assert s["mcc"] == pytest.approx(skm.matthews_corrcoef(t, p))
    assert s["log_loss"] is None and s["auroc_macro"] is None


def test_proba_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    classes = ["a", "b", "c"]
    t = rng.choice(classes, 200)
    logits = rng.normal(size=(200, 3)) + 2 * (np.asarray(classes)[None, :] == t[:, None])
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    r = compute_report(t, pred, proba, classes)
    o = r.overall
    assert o.log_loss == pytest.approx(skm.log_loss(t, proba, labels=classes))
    assert o.auroc is not None and o.auroc.macro == pytest.approx(skm.roc_auc_score(t, proba, multi_class="ovr"))
    assert o.auroc.weighted == pytest.approx(skm.roc_auc_score(t, proba, multi_class="ovr", average="weighted"))
    assert o.top_2_accuracy == pytest.approx(skm.top_k_accuracy_score(t, proba, k=2, labels=classes))
    assert r.calibration is not None and sum(b.count for b in r.calibration.bins) == 200
    assert 0 <= o.ece <= o.mce <= 1  # type: ignore[operator]
    assert r.per_class["a"].auroc == pytest.approx(skm.roc_auc_score(t == "a", proba[:, 0]))


def test_absent_classes_and_tables():
    r = compute_report(["a", "b"], ["a", "a"], classes=["a", "b", "c"])
    assert r.confusion.labels == ["a", "b", "c"]
    assert r.confusion.counts == [[1, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert r.confusion.normalized_true[2] == [None, None, None]
    assert r.per_class["b"].recall == 0 and r.per_class["b"].fn == 1
    assert r.per_class["c"].recall is None  # absent: undefined, not 0
    assert r.overall.recall.macro == pytest.approx(0.5)  # averaged over the classes present only
    assert r.confusion.frame().loc["b", "a"] == 1
    assert r.per_class_frame().loc["a", "tp"] == 1
    with pytest.raises(ValueError):
        compute_report(["a"], ["a"], np.ones((1, 1)))


def test_ece_perfectly_calibrated():
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(np.array(["a", "b"]), proba, ["a", "b"]) == 0
