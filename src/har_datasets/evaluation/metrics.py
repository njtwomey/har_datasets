"""Metric computation: the one place where every reported number is defined.

:func:`compute_report` measures everything (see :mod:`har_datasets.evaluation.report` for the schema) from true
labels, predicted labels and, when available, class probabilities. :func:`score` returns the overall metrics as
a flat ``{name: value}`` dict.

Example:
    >>> score(["a", "b", "b"], ["a", "b", "a"])["accuracy"]
    0.6666666666666666
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn import metrics as skm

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


def confusion_counts(y_true: NDArray[np.str_], y_pred: NDArray[np.str_], labels: Sequence[str]) -> IntMatrix:
    """Counts matrix (rows true, columns predicted) over ``labels``."""
    out: IntMatrix = skm.confusion_matrix(y_true, y_pred, labels=list(labels)).astype(np.int64)
    return out


def calibration(y_true: NDArray[np.str_], proba: FloatArray, classes: Sequence[str], n_bins: int = 15) -> Calibration:
    """Top-label reliability bins, expected (ECE) and maximum (MCE) calibration error."""
    conf = proba.max(axis=1)
    correct = np.asarray(classes)[proba.argmax(axis=1)] == y_true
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
    present = [m for m in per_class.values() if m.support > 0]
    values = [getattr(m, field) for m in present]
    return Averages(macro=_mean(values), micro=micro, weighted=_mean(values, [float(m.support) for m in present]))


def _proba_metrics(
    y_true: NDArray[np.str_], proba: FloatArray, labels: Sequence[str], per_class: dict[str, ClassMetrics]
) -> tuple[dict[str, float | Averages | None], dict[str, dict[str, float | None]]]:
    """Probabilistic overall metrics and per-class AUROC / average precision / Brier."""
    p = np.clip(proba, 0.0, None)
    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    onehot = (y_true[:, None] == np.asarray(labels)[None, :]).astype(np.float64)
    extra: dict[str, dict[str, float | None]] = {}
    for j, c in enumerate(labels):
        pos = onehot[:, j]
        both = 0 < pos.sum() < len(pos)
        extra[c] = {
            "auroc": _f(skm.roc_auc_score(pos, p[:, j])) if both else None,
            "average_precision": _f(skm.average_precision_score(pos, p[:, j])) if pos.any() else None,
            "brier": float(((p[:, j] - pos) ** 2).mean()),
        }
    present = [c for c in labels if per_class[c].support > 0]
    supports = [float(per_class[c].support) for c in present]

    def averaged(key: str, micro: float | None) -> Averages:
        values = [extra[c][key] for c in present]
        return Averages(macro=_mean(values), micro=micro, weighted=_mean(values, supports))

    flat_true, flat_p = onehot.ravel(), p.ravel()
    micro_auc = _f(skm.roc_auc_score(flat_true, flat_p)) if 0 < flat_true.sum() < len(flat_true) else None
    micro_ap = _f(skm.average_precision_score(flat_true, flat_p)) if flat_true.any() else None
    true_idx = onehot.argmax(axis=1)
    p_true = p[np.arange(len(p)), true_idx]
    rank = (p > p_true[:, None]).sum(axis=1)  # classes scored strictly higher than the true one
    k = len(labels)
    conf = p.max(axis=1)
    accuracy = float((np.asarray(labels)[p.argmax(axis=1)] == y_true).mean())
    overall: dict[str, float | Averages | None] = {
        "log_loss": float(-np.log(np.clip(p_true, 1e-15, 1.0)).mean()),
        "brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
        "top_2_accuracy": float((rank < 2).mean()) if k > 2 else None,
        "top_3_accuracy": float((rank < 3).mean()) if k > 3 else None,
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
        ValueError: If ``proba`` is given without ``classes`` or with the wrong width.
    """
    t = np.asarray(y_true).astype(str)
    p = np.asarray(y_pred).astype(str)
    if proba is not None and classes is None:
        raise ValueError("classes must be given with proba")
    labels = list(classes) if classes is not None else sorted(set(t) | set(p))
    extra_labels = sorted((set(t) | set(p)) - set(labels))
    labels += extra_labels
    cm = confusion_counts(t, p, labels)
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
        "cohen_kappa": _f(skm.cohen_kappa_score(t, p, labels=labels)) if n else None,
        "mcc": _f(skm.matthews_corrcoef(t, p)) if n else None,
    }
    calib = None
    if proba is not None:
        pr = np.asarray(proba, dtype=np.float64)
        if pr.shape != (n, len(labels) - len(extra_labels)):
            raise ValueError(f"proba has shape {pr.shape}, expected {(n, len(labels) - len(extra_labels))}")
        pr = np.pad(pr, ((0, 0), (0, len(extra_labels))))
        prob_overall, prob_class = _proba_metrics(t, pr, labels, per_class)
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
