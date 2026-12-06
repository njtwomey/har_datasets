"""Evaluation results: confusion matrix, calibration, per-class and per-fold metrics, comparisons."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from har_datasets.evaluation.report import EvaluationReport, Report
from har_datasets.evaluation.result import Evaluation
from har_datasets.viz.style import (
    AXIS,
    BETTER,
    INK,
    INK_SECONDARY,
    SERIES,
    SURFACE,
    WORSE,
    legend_above,
    new_axes,
    sequential_cmap,
    style_axes,
    title,
)

type Result = Evaluation | EvaluationReport | Report

#: metrics that lie in [0, 1]; others (log loss, Brier, kappa, MCC, switches per minute, ...) get an axis that fits
_UNIT_INTERVAL = re.compile(
    r"accuracy|error_rate|balanced_accuracy|top_\d+_accuracy|g_mean|ece|mce|mean_confidence"
    r"|(precision|recall|f1|jaccard|specificity|auroc|average_precision)_(macro|micro|weighted)"
    r"|segment_edit|segment_f1_\d+|events_(fragmented|merged|deleted|inserted)"
)


def _full(result: Result) -> EvaluationReport | None:
    if isinstance(result, Evaluation):
        return result.report
    return result if isinstance(result, EvaluationReport) else None


def _pooled(result: Result) -> Report:
    full = _full(result)
    if full is not None:
        return full.pooled
    assert isinstance(result, Report)
    return result


def plot_confusion(
    result: Result, normalize: Literal["true", "pred"] | None = "true", *, ax: Axes | None = None
) -> Axes:
    """The pooled contingency table as a heatmap (rows: true class, columns: predicted).

    Args:
        result: An evaluation, its report, or a single report.
        normalize: ``"true"`` (each row sums to 1: recall on the diagonal), ``"pred"`` (columns: precision) or
            None (counts).
        ax: Axes to draw on.

    Returns:
        The axes.
    """
    conf = _pooled(result).confusion
    M = conf.frame(normalize).to_numpy()
    n = len(conf.labels)
    ax = new_axes(ax, (0.45 * n + 2.5, 0.45 * n + 1.5))
    vmax = 1.0 if normalize else float(np.nanmax(M))
    image = ax.imshow(M, cmap=sequential_cmap(), vmin=0, vmax=vmax)
    if n <= 20:
        size = 9 if n <= 8 else 7 if n <= 14 else 5
        for i in range(n):
            for j in range(n):
                v = M[i, j]
                if np.isnan(v) or v == 0 or (normalize and v < 0.005):  # nothing that rounds to 0 %
                    continue
                text = f"{100 * v:.0f}" if normalize else f"{int(v)}"
                ax.text(j, i, text, ha="center", va="center", fontsize=size, color=SURFACE if v > 0.55 * vmax else INK)
    ax.set_xticks(range(n), conf.labels, rotation=45, ha="right")
    ax.set_yticks(range(n), conf.labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    style_axes(ax, grid=None)
    for spine in ax.spines.values():
        spine.set_visible(False)
    label = {"true": "% of true class", "pred": "% of predicted class", None: "windows"}[normalize]
    bar = ax.figure.colorbar(image, ax=ax, shrink=0.7, label=label)
    bar.outline.set_visible(False)
    if normalize:
        bar.set_ticks([0, 0.5, 1], labels=["0", "50", "100"])
    title(ax, "Confusion matrix")
    return ax


def plot_reliability(result: Result, *, min_count: int = 20, log_counts: bool = True) -> Figure:
    """Reliability diagram: accuracy against confidence per bin, with the number of windows per bin below.

    Bins with fewer than ``min_count`` windows are drawn as hollow points off the line: their accuracy is noise.
    Counts use a log axis by default, since confident bins usually dwarf the rest.

    Raises:
        ValueError: If the model gave no probabilities.
    """
    import matplotlib.pyplot as plt

    cal = _pooled(result).calibration
    if cal is None:
        raise ValueError("No calibration: the model has no predict_proba")
    fig, (ax, counts) = plt.subplots(2, 1, sharex=True, figsize=(5, 5.5), height_ratios=[3, 1], layout="constrained")
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, label="perfectly calibrated")
    used = [b for b in cal.bins if b.count > 0 and b.confidence is not None and b.accuracy is not None]
    solid = [b for b in used if b.count >= min_count]
    sparse = [b for b in used if b.count < min_count]
    ax.plot(
        [b.confidence for b in solid], [b.accuracy for b in solid], color=SERIES[0], linewidth=2, marker="o",
        markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label="model",
    )  # fmt: skip
    if sparse:
        ax.plot(
            [b.confidence for b in sparse], [b.accuracy for b in sparse], linestyle="none", marker="o",
            markersize=7, markerfacecolor=SURFACE, markeredgecolor=SERIES[0], markeredgewidth=1.5,
            label=f"bins with < {min_count} windows",
        )  # fmt: skip
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("accuracy")
    ax.legend(frameon=False, fontsize="small", loc="upper left")
    style_axes(ax, grid="both")
    title(ax, f"Reliability · ECE {cal.ece:.3f} · MCE {cal.mce:.3f}")
    centres = [(b.lower + b.upper) / 2 for b in cal.bins]
    widths = [0.9 * (b.upper - b.lower) for b in cal.bins]
    counts.bar(centres, [b.count for b in cal.bins], width=widths, color=SERIES[0])
    counts.set_ylabel("windows")
    if log_counts:
        counts.set_yscale("log")
    counts.set_xlabel("confidence (probability of the predicted class)")
    style_axes(counts)
    return fig


def plot_per_class(result: Result, metric: str = "f1", *, ax: Axes | None = None) -> Axes:
    """A per-class metric, best at the top: mean ± sd over folds when folds exist, else the pooled value."""
    full = _full(result)
    values: dict[str, tuple[float, float]] = {}
    if full is not None and full.folds:
        for c, stats in full.per_class_across_folds.items():
            s = stats.get(metric)
            if s is not None and s.mean is not None:
                values[c] = (s.mean, s.std or 0.0)
        source = "mean ± sd over folds"
    else:
        for c, m in _pooled(result).per_class.items():
            v = getattr(m, metric)
            if v is not None:
                values[c] = (float(v), 0.0)
        source = "pooled"
    order = sorted(values, key=lambda c: values[c][0])
    means = np.array([values[c][0] for c in order])
    sds = np.array([values[c][1] for c in order])
    ax = new_axes(ax, (7, 0.32 * len(order) + 1))
    ax.barh(order, means, height=0.6, color=SERIES[0], xerr=sds if sds.any() else None,
            error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "capsize": 0})  # fmt: skip
    for y, (m, s) in enumerate(zip(means, sds, strict=True)):
        ax.text(m + s + 0.01, y, f"{m:.2f}", va="center", fontsize="small", color=INK_SECONDARY)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(f"{metric} ({source})")
    style_axes(ax, grid="x")
    title(ax, f"Per-class {metric}")
    return ax


def plot_folds(result: Evaluation | EvaluationReport, metric: str = "f1_macro", *, ax: Axes | None = None) -> Axes:
    """One dot per outer fold (labelled by its test subjects), with the mean as a vertical line."""
    report = result.report if isinstance(result, Evaluation) else result
    vals = [f.report.flat().get(metric) for f in report.folds]
    labels = []
    for f in report.folds:
        subjects = ",".join(f.test_subjects)
        labels.append(f"{f.fold}: {subjects if len(subjects) <= 20 else subjects[:19] + '…'}")
    ax = new_axes(ax, (6, 0.3 * len(vals) + 1.2))
    ys = [i for i, v in enumerate(vals) if v is not None]
    xs = [float(v) for v in vals if v is not None]
    ax.scatter(xs, ys, s=64, color=SERIES[0], edgecolors=SURFACE, linewidths=1.5, zorder=3)
    if xs:
        mean = float(np.mean(xs))
        ax.axvline(mean, color=INK_SECONDARY, linewidth=1)
        ax.text(mean, len(vals) - 0.4, f" mean {mean:.3f}", color=INK_SECONDARY, fontsize="small", va="bottom")
    ax.set_yticks(range(len(vals)), labels)
    ax.set_ylim(len(vals) - 0.3, -0.7)
    ax.set_xlabel(metric)
    ax.set_ylabel("fold: test subjects")
    style_axes(ax, grid="x")
    title(ax, f"{metric} per fold ({report.strategy})")
    return ax


def plot_subjects(
    results: Evaluation | Mapping[str, Evaluation], metric: str = "f1_macro", *, ax: Axes | None = None
) -> Axes:
    """Every test subject's score, worst to best: how differently a model works for different people.

    Scores are recomputed per subject from the out-of-fold predictions (see
    :func:`~har_datasets.evaluation.scores`), so this works for any strategy. Several results (``{name: result}``,
    tested on the same subjects) are drawn as one series each, with subjects ordered by the first. A single
    result also shows its mean over folds as a line.
    """
    from har_datasets.evaluation.comparison import LOWER_IS_BETTER, scores

    single = isinstance(results, Evaluation)
    named: dict[str, Evaluation] = {"result": results} if isinstance(results, Evaluation) else dict(results)
    table = scores(named, metric, unit="subject")
    wide = table.pivot(index="block", columns="method", values="score")
    first = next(iter(named))
    wide = wide.sort_values(first, ascending=metric not in LOWER_IS_BETTER)
    xs = np.arange(len(wide))
    ax = new_axes(ax, (max(6.0, 0.3 * len(wide) + 2), 3.4))
    if single:
        mean = named[first].report.across_folds[metric].mean
        if mean is not None:
            ax.axhline(mean, color=AXIS, linewidth=2, zorder=1)
            ax.text(xs[-1] + 0.4, mean, "mean over folds", color=INK_SECONDARY, fontsize="small", ha="right",
                    va="bottom")  # fmt: skip
    for k, name in enumerate(named):
        ax.scatter(xs, wide[name].to_numpy(), s=40, color=SERIES[k % len(SERIES)], edgecolors=SURFACE,
                   linewidths=1, zorder=3, label=name)  # fmt: skip
    ax.set_xticks(xs, [str(s) for s in wide.index], rotation=90 if len(wide) > 30 else 0)
    order = "" if single else f", ordered by {first}"
    ax.set_xlabel(f"subject (worst to best{order})")
    ax.set_ylabel(metric)
    pad = None if single else legend_above(ax)
    style_axes(ax)
    title(ax, f"{metric} of every test subject", pad=pad)
    return ax


def plot_comparison(
    results: Mapping[str, Evaluation | EvaluationReport], metric: str = "f1_macro", *, ax: Axes | None = None
) -> Axes:
    """Several evaluations side by side: mean ± sd of a metric over folds, in the order given (first on top).

    The axis ends just past 1 for metrics that lie in [0, 1] (accuracy, F1, AUROC, ...) and fits the bars for any
    other (log loss, kappa, ...).
    """
    names = list(results)
    stats = [(r.report if isinstance(r, Evaluation) else r).across_folds[metric] for r in results.values()]
    means = np.array([s.mean if s.mean is not None else np.nan for s in stats])
    sds = np.array([s.std or 0.0 for s in stats])
    ax = new_axes(ax, (7, 0.45 * len(names) + 1))
    ys = np.arange(len(names))
    ax.barh(ys, means, height=0.6, color=SERIES[0], xerr=sds,
            error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "capsize": 0})  # fmt: skip
    lo, hi = _bar_span(means, sds, bounded=_UNIT_INTERVAL.fullmatch(metric) is not None)
    for y, m, s in zip(ys, means, sds, strict=True):
        if not np.isnan(m):
            ax.text(m + s + 0.01 * (hi - lo), float(y), f"{m:.3f}", va="center", fontsize="small", color=INK_SECONDARY)
    ax.set_yticks(ys, names)
    ax.invert_yaxis()
    ax.set_xlim(lo, hi)
    ax.set_xlabel(f"{metric} (mean ± sd over folds)")
    style_axes(ax, grid="x")
    title(ax, f"Comparison: {metric}")
    return ax


def _bar_span(means: np.ndarray, sds: np.ndarray, *, bounded: bool) -> tuple[float, float]:
    """Axis limits that show every bar, its error bar and its value (at most 1.12 for metrics in [0, 1])."""
    finite = ~np.isnan(means)
    if not finite.any():
        return 0.0, 1.0
    top = float(np.max(means[finite] + sds[finite]))
    bottom = float(np.min(means[finite] - sds[finite]))
    if bounded:
        return 0.0, min(1.12, top + 0.15)
    lo = bottom if float(np.min(means[finite])) < 0 else 0.0  # below 0 only for a negative bar
    hi = max(0.0, top)
    span = (hi - lo) or 1.0
    return (lo - 0.05 * span if lo < 0 else 0.0), hi + 0.15 * span


def plot_class_delta(
    baseline: Result,
    other: Result,
    metric: str = "f1",
    *,
    labels: tuple[str, str] = ("baseline", "other"),
    ax: Axes | None = None,
) -> Axes:
    """Per-class change of a pooled metric from ``baseline`` to ``other`` (blue: better, red: worse)."""
    a, b = _pooled(baseline).per_class, _pooled(other).per_class
    deltas: dict[str, float] = {}
    for c in a.keys() & b.keys():
        va, vb = getattr(a[c], metric), getattr(b[c], metric)
        if va is not None and vb is not None:
            deltas[c] = float(vb) - float(va)
    order = sorted(deltas, key=lambda c: deltas[c])
    vals = np.array([deltas[c] for c in order])
    ax = new_axes(ax, (7, 0.32 * len(order) + 1.2))
    shown = np.where(np.abs(vals) < 0.005, 0.0, vals)  # a change that rounds to 0.00 is no change
    ax.barh(order, shown, height=0.6, color=[BETTER if v > 0 else WORSE if v < 0 else AXIS for v in shown])
    ax.axvline(0, color=AXIS, linewidth=1)
    span = (float(np.abs(vals).max()) if len(vals) else 0.0) or 0.05
    for y, v in enumerate(shown):
        ax.text(v + (0.02 if v >= 0 else -0.02) * span, y, f"{v:+.2f}" if v else "0.00", va="center",
                ha="left" if v >= 0 else "right", fontsize="small", color=INK_SECONDARY)  # fmt: skip
    ax.set_xlim(-1.25 * span, 1.25 * span)
    ax.set_xlabel(f"change in {metric}: {labels[1]} minus {labels[0]}")
    handles = []
    if (shown > 0).any():
        handles.append(Patch(color=BETTER, label=f"better with {labels[1]}"))
    if (shown < 0).any():
        handles.append(Patch(color=WORSE, label=f"worse with {labels[1]}"))
    pad = legend_above(ax, handles)
    style_axes(ax, grid="x")
    title(ax, f"Per-class {metric}: {labels[1]} vs {labels[0]}", pad=pad)
    return ax
