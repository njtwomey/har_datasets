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


def test_ece_matches_its_definition():
    rng = np.random.default_rng(4)
    classes = ["a", "b", "c"]
    proba = rng.dirichlet(np.ones(3) * 0.7, size=600)
    t = np.array([rng.choice(classes, p=p) for p in proba])  # calibrated by construction, up to noise
    conf, pred = proba.max(1), np.asarray(classes)[proba.argmax(1)]
    edges = np.minimum((conf * 15).astype(int), 14)
    expected = sum(
        (edges == b).mean() * abs((t[edges == b] == pred[edges == b]).mean() - conf[edges == b].mean())
        for b in range(15)
        if (edges == b).any()
    )
    assert expected_calibration_error(t, proba, classes) == pytest.approx(expected)
    assert expected_calibration_error(t, proba, classes) < 0.1
    overconfident = np.eye(3)[rng.integers(0, 3, 600)]  # always certain, right a third of the time
    assert expected_calibration_error(t, overconfident, classes) == pytest.approx(1 - (t == np.asarray(classes)[
        overconfident.argmax(1)]).mean())  # fmt: skip


@pytest.mark.parametrize("seed", range(5))
def test_averages_follow_sklearn_with_ties_and_absent_classes(seed):
    """Macro / weighted averages run over the classes in y_true or y_pred (scikit-learn's labels=None)."""
    rng = np.random.default_rng(seed)
    classes = ["a", "b", "c", "d", "e"]  # "d" is predicted but never true; "e" is neither
    t = rng.choice(["a", "b", "c"], 40)
    p = np.where(rng.random(40) < 0.5, t, rng.choice(["a", "b", "d"], 40))
    flat = compute_report(t, p, classes=classes).flat()
    for avg in ("macro", "weighted", "micro"):
        kw = {"average": avg, "zero_division": 0}
        assert flat[f"precision_{avg}"] == pytest.approx(skm.precision_score(t, p, **kw)), avg
        assert flat[f"recall_{avg}"] == pytest.approx(skm.recall_score(t, p, **kw)), avg
        assert flat[f"f1_{avg}"] == pytest.approx(skm.f1_score(t, p, **kw)), avg
        assert flat[f"jaccard_{avg}"] == pytest.approx(skm.jaccard_score(t, p, **kw)), avg
    with pytest.warns(UserWarning):  # scikit-learn notes the predicted-only class; we score the true ones
        assert flat["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(t, p))
    assert flat["accuracy"] == pytest.approx(skm.accuracy_score(t, p))


def test_top_k_shares_credit_among_tied_classes():
    classes = ["a", "b", "c", "d"]
    proba = np.array([
        [0.25, 0.25, 0.25, 0.25],  # four-way tie: the true class is in the top 2 for half of the tie orders
        [0.5, 0.2, 0.2, 0.1],  # true "b" ties with "c" for second place: in the top 2 half the time
        [0.1, 0.2, 0.3, 0.4],  # no tie
    ])  # fmt: skip
    t = np.array(["a", "b", "a"])
    o = compute_report(t, np.array(["a", "a", "d"]), proba, classes).overall
    assert o.top_2_accuracy == pytest.approx((0.5 + 0.5 + 0) / 3)
    assert o.top_3_accuracy == pytest.approx((0.75 + 1 + 0) / 3)
    rng = np.random.default_rng(0)  # without ties, as scikit-learn
    proba = rng.dirichlet(np.ones(4), size=50)
    t = rng.choice(classes, 50)
    o = compute_report(t, np.asarray(classes)[proba.argmax(1)], proba, classes).overall
    assert o.top_2_accuracy == pytest.approx(skm.top_k_accuracy_score(t, proba, k=2, labels=classes))


def test_non_finite_probabilities_are_refused_and_zeros_clipped():
    t, p = np.array(["a", "b"]), np.array(["a", "a"])
    with pytest.raises(ValueError, match="non-finite"):
        compute_report(t, p, np.array([[1.0, 0.0], [np.nan, np.nan]]), ["a", "b"])
    o = compute_report(t, p, np.array([[1.0, 0.0], [1.0, 0.0]]), ["a", "b"]).overall
    assert o.log_loss is not None and np.isfinite(o.log_loss)
    assert o.log_loss == pytest.approx(skm.log_loss(t, [[1.0, 0.0], [1.0, 0.0]], labels=["a", "b"]))


def _one_call_each(t, pred, proba, classes):
    """The numbers as computed before the shared sort: one scikit-learn call per metric (the reference)."""
    labels = list(classes) + sorted((set(t) | set(pred)) - set(classes))
    p = np.clip(proba, 0.0, None)
    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    onehot = (t[:, None] == np.asarray(classes)[None, :]).astype(np.float64)
    per_class = {}
    for j, c in enumerate(classes):
        pos = onehot[:, j]
        auroc = skm.roc_auc_score(pos, p[:, j]) if 0 < pos.sum() < len(pos) else None
        per_class[c] = (auroc, skm.average_precision_score(pos, p[:, j]) if pos.any() else None)
    micro = (skm.roc_auc_score(onehot.ravel(), p.ravel()), skm.average_precision_score(onehot.ravel(), p.ravel()))
    cm = skm.confusion_matrix(t, pred, labels=labels)
    return per_class, micro, cm, skm.cohen_kappa_score(t, pred, labels=labels), skm.matthews_corrcoef(t, pred)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("decimals", [None, 1, 2])
def test_shared_sort_gives_scikit_learns_numbers_exactly(seed, decimals):
    """AUROC, average precision (per class and micro), confusion, kappa and MCC: identical, not just close, ties too."""
    rng = np.random.default_rng(seed)
    classes = ["a", "b", "c", "d"]
    n = int(rng.integers(5, 400))
    t = rng.choice(classes[:3] if seed % 2 else classes, n)  # odd seeds: "d" is never true
    proba = rng.dirichlet(np.ones(4), size=n)
    if decimals is not None:  # ties within and across classes, like a forest's votes
        proba = np.round(proba, decimals)
    pred = np.where(rng.random(n) < 0.6, t, rng.choice(classes, n))
    report = compute_report(t, pred, proba, classes)
    per_class, micro, cm, kappa, mcc = _one_call_each(t, pred, proba, classes)
    for c in classes:
        assert (report.per_class[c].auroc, report.per_class[c].average_precision) == per_class[c], c
    assert (report.overall.auroc.micro, report.overall.average_precision.micro) == micro
    assert report.confusion.counts == cm.tolist()
    assert report.overall.cohen_kappa == kappa and report.overall.mcc == mcc


def test_ranking_scores_edge_cases():
    from har_datasets.evaluation.metrics import ranking_scores

    s = np.array([0.1, 0.4, 0.4, 0.9])
    assert ranking_scores(np.zeros(4, bool), s) == (None, None)  # no positives
    auroc, ap = ranking_scores(np.ones(4, bool), s)
    assert auroc is None and ap == skm.average_precision_score(np.ones(4), s)  # one class: no AUROC
    positive = np.array([False, True, False, True])
    assert ranking_scores(positive, s) == (skm.roc_auc_score(positive, s), skm.average_precision_score(positive, s))
    flat = np.full(4, 0.5)  # every score tied
    assert ranking_scores(positive, flat) == (0.5, 0.5)


def test_labels_outside_the_classes_are_counted_like_scikit_learn():
    t, p = np.array(["a", "b", "zz", "a"]), np.array(["a", "yy", "b", "b"])
    r = compute_report(t, p, classes=["a", "b"])
    labels = ["a", "b", "yy", "zz"]
    assert r.confusion.labels == labels
    assert r.confusion.counts == skm.confusion_matrix(t, p, labels=labels).tolist()
    assert r.overall.cohen_kappa == skm.cohen_kappa_score(t, p, labels=labels)
    assert r.overall.mcc == skm.matthews_corrcoef(t, p)
