"""Metric computation: the one place where every reported number is defined.

:func:`compute_report` measures everything (see :mod:`har_datasets.evaluation.report` for the schema and its
conventions) from true labels, predicted labels and, when available, class probabilities. :func:`score` returns the
overall metrics as a flat ``{name: value}`` dict. Label metrics match scikit-learn's, macro and weighted averages
included; top-k accuracy gives fractional credit for ties (a true class tied with others at the k-th place counts
as the share of tie orders that keep it in the top k), so uniform probabilities score k / n_classes.

Example:
    >>> score(["a", "b", "b"], ["a", "b", "a"])["accuracy"]
    0.6666666666666666
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid

from har_datasets.core.types import FloatArray
from har_datasets.evaluation.report import (
    Averages,
    Calibration,
    CalibrationBin,
    ClassMetrics,
    Confusion,
    OverallMetrics,
    Report,
)

type IntMatrix = NDArray[np.int64]


def _div(a: float, b: float) -> float | None:
    return float(a / b) if b > 0 else None


def _f(x: float) -> float | None:
    """NaN / inf -> None."""
    return float(x) if np.isfinite(x) else None


def _mean(values: list[float | None], weights: list[float] | None = None) -> float | None:
    pairs = [(v, w) for v, w in zip(values, weights or [1.0] * len(values), strict=True) if v is not None]
    total = sum(w for _, w in pairs)
    return float(sum(v * w for v, w in pairs) / total) if pairs and total > 0 else None


def _codes(values: NDArray[np.str_], labels: Sequence[str]) -> NDArray[np.intp]:
    """Position of every value in ``labels`` (-1 for values not among them)."""
    codes: NDArray[np.intp] = pd.Categorical(values, categories=list(labels)).codes.astype(np.intp)
    return codes


def _bincount_confusion(true: NDArray[np.intp], pred: NDArray[np.intp], k: int) -> IntMatrix:
    keep = (true >= 0) & (pred >= 0)
    out: IntMatrix = np.bincount(true[keep] * k + pred[keep], minlength=k * k).reshape(k, k).astype(np.int64)
    return out


def confusion_counts(y_true: NDArray[np.str_], y_pred: NDArray[np.str_], labels: Sequence[str]) -> IntMatrix:
    """Counts matrix (rows true, columns predicted) over ``labels`` (pairs with a label outside them are left out)."""
    return _bincount_confusion(_codes(y_true, labels), _codes(y_pred, labels), len(labels))


def _kappa(cm: IntMatrix) -> float | None:
    """Cohen's kappa from the confusion matrix (scikit-learn's ``cohen_kappa_score``, operation for operation)."""
    confusion = cm.astype(np.float64)
    sum0, sum1 = confusion.sum(axis=0), confusion.sum(axis=1)
    total = sum0.sum()
    if total == 0:
        return None
    expected = np.outer(sum0, sum1) / total
    weights = np.ones(cm.shape)
    np.fill_diagonal(weights, 0)
    denominator = (weights * expected).sum()
    if denominator == 0:
        return None
    return _f(float(1 - (weights * confusion).sum() / denominator))


def _mcc(cm: IntMatrix) -> float:
    """Matthews' correlation coefficient from the confusion matrix (scikit-learn's ``matthews_corrcoef``)."""
    t_sum = cm.sum(axis=1, dtype=np.float64)
    p_sum = cm.sum(axis=0, dtype=np.float64)
    n_correct = np.trace(cm, dtype=np.float64)
    n_samples = p_sum.sum()
    cov_ytyp = n_correct * n_samples - np.dot(t_sum, p_sum)
    cov_ypyp = n_samples**2 - np.dot(p_sum, p_sum)
    cov_ytyt = n_samples**2 - np.dot(t_sum, t_sum)
    product = cov_ypyp * cov_ytyt
    return 0.0 if product == 0 else float(cov_ytyp / np.sqrt(product))


def ranking_scores(positive: NDArray[np.bool_], score: FloatArray) -> tuple[float | None, float | None]:
    """AUROC and average precision of ``score`` for the windows marked ``positive``, from one shared sort.

    The same arithmetic as scikit-learn's ``roc_auc_score`` and ``average_precision_score`` (step by step, so the
    numbers are identical, ties included), without sorting twice.

    Returns:
        ``(auroc, average_precision)``: AUROC is None unless both classes are present, average precision without
        positives.
    """
    n_pos = int(positive.sum())
    if n_pos == 0:
        return None, None
    order = np.argsort(score)[::-1]  # the order within ties does not matter: only the ends of tie runs are used
    s = score[order]
    thresholds = np.concatenate((np.flatnonzero(np.diff(s)), [len(s) - 1]))
    tps = np.cumsum(positive[order].astype(np.float64), dtype=np.float64)[thresholds]
    fps = 1 + thresholds.astype(np.float64) - tps
    precision = np.concatenate(((tps / (tps + fps))[::-1], [1.0]))
    recall = np.concatenate(((tps / tps[-1])[::-1], [0.0]))
    ap = float(max(0.0, -np.sum(np.diff(recall) * precision[:-1])))
    if n_pos == len(positive):
        return None, _f(ap)
    if len(fps) > 2:  # drop collinear points, as roc_curve(drop_intermediate=True)
        corners = np.flatnonzero(np.concatenate(([True], np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), [True])))
        fps, tps = fps[corners], tps[corners]
    fps, tps = np.concatenate(([0.0], fps)), np.concatenate(([0.0], tps))
    return _f(float(trapezoid(tps / tps[-1], fps / fps[-1]))), _f(ap)


def calibration(y_true: NDArray[np.str_], proba: FloatArray, classes: Sequence[str], n_bins: int = 15) -> Calibration:
    """Top-label reliability bins, expected (ECE) and maximum (MCE) calibration error."""
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == _codes(y_true, classes)
    which = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    bins, ece, mce = [], 0.0, 0.0
    for b in range(n_bins):
        mask = which == b
        count = int(mask.sum())
        c = float(conf[mask].mean()) if count else None
        a = float(correct[mask].mean()) if count else None
        if c is not None and a is not None:
            gap = abs(a - c)
            ece += count / len(conf) * gap
            mce = max(mce, gap)
        bins.append(CalibrationBin(lower=b / n_bins, upper=(b + 1) / n_bins, count=count, confidence=c, accuracy=a))
    return Calibration(n_bins=n_bins, ece=float(ece), mce=float(mce), bins=bins)


def expected_calibration_error(y_true: ArrayLike, proba: ArrayLike, classes: Sequence[str], n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    return calibration(np.asarray(y_true).astype(str), np.asarray(proba, dtype=np.float64), classes, n_bins).ece


def _per_class(cm: IntMatrix, labels: Sequence[str]) -> dict[str, ClassMetrics]:
    n = int(cm.sum())
    out = {}
    for i, c in enumerate(labels):
        tp = int(cm[i, i])
        support, predicted = int(cm[i].sum()), int(cm[:, i].sum())
        fp, fn = predicted - tp, support - tp
        tn = n - tp - fp - fn
        present = support > 0
        precision = _div(tp, predicted) if predicted else (0.0 if present else None)
        recall = _div(tp, support)
        f1 = (
            (2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0)
            if (precision is not None and recall is not None)
            else None
        )
        out[c] = ClassMetrics(
            support=support, predicted=predicted, tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall,
            specificity=_div(tn, tn + fp), f1=f1, jaccard=_div(tp, tp + fp + fn),
        )  # fmt: skip
    return out


def _averages(per_class: dict[str, ClassMetrics], field: str, micro: float | None) -> Averages:
    """Macro and support-weighted averages over the classes in the true or predicted labels.

    This is scikit-learn's convention (``labels=None``, ``zero_division=0``): a class that is predicted but never
    true, or true but never predicted, counts with 0 where its value is undefined. Specificity, which scikit-learn
    lacks, leaves undefined values out instead.
    """
    seen = [m for m in per_class.values() if m.support > 0 or m.predicted > 0]
    values: list[float | None] = [getattr(m, field) for m in seen]
    if field != "specificity":
        values = [0.0 if v is None else v for v in values]
    return Averages(macro=_mean(values), micro=micro, weighted=_mean(values, [float(m.support) for m in seen]))


def _proba_metrics(
    true: NDArray[np.intp], proba: FloatArray, labels: Sequence[str], per_class: dict[str, ClassMetrics]
) -> tuple[dict[str, float | Averages | None], dict[str, dict[str, float | None]]]:
    """Probabilistic overall metrics and per-class AUROC / average precision / Brier (``true``: label positions)."""
    p = np.clip(proba, 0.0, None)
    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    onehot = np.zeros(p.shape)
    onehot[np.arange(len(true)), true] = 1.0
    extra: dict[str, dict[str, float | None]] = {}
    for j, c in enumerate(labels):
        pos = onehot[:, j]
        auroc, ap = ranking_scores(pos > 0, np.ascontiguousarray(p[:, j]))
        extra[c] = {"auroc": auroc, "average_precision": ap, "brier": float(((p[:, j] - pos) ** 2).mean())}
    present = [c for c in labels if per_class[c].support > 0]
    supports = [float(per_class[c].support) for c in present]

    def averaged(key: str, micro: float | None) -> Averages:
        values = [extra[c][key] for c in present]
        return Averages(macro=_mean(values), micro=micro, weighted=_mean(values, supports))

    micro_auc, micro_ap = ranking_scores(onehot.ravel() > 0, p.ravel())
    p_true = p[np.arange(len(p)), true]
    higher = (p > p_true[:, None]).sum(axis=1)  # classes scored strictly higher than the true one
    tied = (p == p_true[:, None]).sum(axis=1)  # classes scored the same, the true one included

    def top(k: int) -> float:
        """Top-k accuracy; a tie at the k-th place counts the share of tie orders that put the true class first."""
        return float(np.clip((k - higher) / tied, 0.0, 1.0).mean())

    K = len(labels)
    conf = p.max(axis=1)
    accuracy = float((p.argmax(axis=1) == true).mean())
    eps = float(np.finfo(np.float64).eps)  # as scikit-learn's log_loss
    overall: dict[str, float | Averages | None] = {
        "log_loss": float(-np.log(np.clip(p_true, eps, 1.0 - eps)).mean()),
        "brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
        "top_2_accuracy": top(2) if K > 2 else None,
        "top_3_accuracy": top(3) if K > 3 else None,
        "auroc": averaged("auroc", micro_auc),
        "average_precision": averaged("average_precision", micro_ap),
        "mean_confidence": float(conf.mean()),
        "overconfidence": float(conf.mean() - accuracy),
    }
    return overall, extra


def compute_report(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    proba: ArrayLike | None = None,
    classes: Sequence[str] | None = None,
    n_bins: int = 15,
) -> Report:
    """Measure everything about one set of predictions.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        proba: Optional probabilities ``(n, len(classes))``; enables the probabilistic metrics and calibration.
        classes: Label set (and column order of ``proba``). Defaults to the labels seen in ``y_true`` /
            ``y_pred``. Passing the full class list keeps confusion matrices the same shape across folds.
        n_bins: Calibration bins.

    Returns:
        The full :class:`~har_datasets.evaluation.report.Report`.

    Raises:
        ValueError: If ``proba`` is given without ``classes``, with the wrong width, or with non-finite values
            (NaN or infinity, e.g. from a diverged model).
    """
    t = np.asarray(y_true).astype(str)
    p = np.asarray(y_pred).astype(str)
    if proba is not None and classes is None:
        raise ValueError("classes must be given with proba")
    seen = set(pd.unique(t).tolist()) | set(pd.unique(p).tolist())
    labels = list(classes) if classes is not None else sorted(seen)
    extra_labels = sorted(seen - set(labels))
    labels += extra_labels
    true, pred = _codes(t, labels), _codes(p, labels)
    cm = _bincount_confusion(true, pred, len(labels))
    per_class = _per_class(cm, labels)
    n = int(cm.sum())
    tp_sum = int(np.trace(cm))
    fp_sum = n - tp_sum
    tn_sum = sum(m.tn for m in per_class.values())
    present = [m for m in per_class.values() if m.support > 0]
    recalls = [m.recall for m in present if m.recall is not None]
    k_true = len(present)
    balanced = _mean(list(recalls))
    accuracy = tp_sum / n if n else 0.0
    overall: dict[str, object] = {
        "n_samples": n,
        "n_classes_true": k_true,
        "n_classes_predicted": sum(1 for m in per_class.values() if m.predicted > 0),
        "accuracy": accuracy,
        "error_rate": 1.0 - accuracy,
        "balanced_accuracy": balanced,
        "balanced_accuracy_adjusted": (balanced - 1 / k_true) / (1 - 1 / k_true)
        if balanced is not None and k_true > 1
        else None,
        # single-label multi-class: micro precision = micro recall = micro F1 = accuracy
        "precision": _averages(per_class, "precision", accuracy),
        "recall": _averages(per_class, "recall", accuracy),
        "f1": _averages(per_class, "f1", accuracy),
        "jaccard": _averages(per_class, "jaccard", _div(tp_sum, tp_sum + 2 * fp_sum)),
        "specificity": _averages(per_class, "specificity", _div(tn_sum, tn_sum + fp_sum)),
        "g_mean": float(np.exp(np.mean(np.log(np.maximum(recalls, 1e-12)))))
        if recalls and min(recalls) > 0
        else (0.0 if recalls else None),
        "cohen_kappa": _kappa(cm) if n else None,
        "mcc": _f(_mcc(cm)) if n else None,
    }
    calib = None
    if proba is not None:
        pr = np.asarray(proba, dtype=np.float64)
        if pr.shape != (n, len(labels) - len(extra_labels)):
            raise ValueError(f"proba has shape {pr.shape}, expected {(n, len(labels) - len(extra_labels))}")
        if not np.isfinite(pr).all():
            bad = int((~np.isfinite(pr)).any(axis=1).sum())
            raise ValueError(f"proba has non-finite values (NaN or infinity) in {bad} of {n} rows")
        pr = np.pad(pr, ((0, 0), (0, len(extra_labels))))
        prob_overall, prob_class = _proba_metrics(true, pr, labels, per_class)
        overall |= prob_overall
        per_class = {c: m.model_copy(update=prob_class[c]) for c, m in per_class.items()}
        pn = pr / np.clip(pr.sum(axis=1, keepdims=True), 1e-12, None)
        calib = calibration(t, pn, labels, n_bins)
        overall |= {"ece": calib.ece, "mce": calib.mce}
    with np.errstate(invalid="ignore", divide="ignore"):
        rows = cm.sum(axis=1, keepdims=True)
        cols = cm.sum(axis=0, keepdims=True)
        norm_true = np.where(rows > 0, cm / np.maximum(rows, 1), np.nan)
        norm_pred = np.where(cols > 0, cm / np.maximum(cols, 1), np.nan)
    confusion = Confusion(
        labels=labels,
        counts=cm.tolist(),
        normalized_true=[[_f(v) for v in row] for row in norm_true],
        normalized_pred=[[_f(v) for v in row] for row in norm_pred],
    )
    return Report(
        overall=OverallMetrics.model_validate(overall), per_class=per_class, confusion=confusion, calibration=calib
    )


def score(
    y_true: ArrayLike, y_pred: ArrayLike, proba: ArrayLike | None = None, classes: Sequence[str] | None = None
) -> dict[str, float | None]:
    """All overall metrics as a flat dict (``accuracy``, ``f1_macro``, ``auroc_weighted``, ``ece``, ...)."""
    return compute_report(y_true, y_pred, proba, classes).overall.flat()
