"""Statistical comparisons: paired scores, differences with confidence intervals, critical-difference diagrams."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from scipy import stats

from har_datasets.evaluation.comparison import Comparison
from har_datasets.viz.style import (
    AXIS,
    BETTER,
    INK,
    INK_SECONDARY,
    MUTED,
    SERIES,
    SURFACE,
    WORSE,
    legend_above,
    new_axes,
    style_axes,
    title,
)


def plot_paired(comparison: Comparison, *, ax: Axes | None = None) -> Axes:
    """Every block's score under every method, joined by a line (a subject, fold or dataset per line).

    Parallel lines mean a consistent difference; crossing lines mean the methods' order depends on the block. The
    mean of each method is marked with its 95 % confidence interval.
    """
    wide = comparison.wide()
    methods = comparison.methods
    ax = new_axes(ax, (1.4 * len(methods) + 2.5, 4.2))
    xs = np.arange(len(methods))
    M = wide.to_numpy(dtype=np.float64)
    for row in M:
        ax.plot(xs, row, color=MUTED, linewidth=1, zorder=1)
    ax.scatter(np.tile(xs, len(M)), M.ravel(), s=14, color=INK_SECONDARY, zorder=2, linewidths=0)
    means = M.mean(0)
    half = stats.t.ppf(0.975, len(M) - 1) * M.std(0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else np.zeros(len(xs))
    ax.errorbar(xs, means, yerr=half, fmt="D", color=SERIES[0], markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=1.5, elinewidth=2, capsize=0, zorder=3)  # fmt: skip
    for x, m in zip(xs, means, strict=True):
        ax.text(float(x) + 0.08, float(m), f"{m:.3f}", va="center", fontsize="small", color=INK)
    ax.set_xticks(
        xs,
        methods,
        rotation=20 if max(len(m) for m in methods) > 12 else 0,
        ha="right" if max(len(m) for m in methods) > 12 else "center",
    )
    ax.set_xlim(-0.4, len(methods) - 0.4)
    ax.set_ylabel(comparison.metric)
    handles = [
        Line2D([], [], color=MUTED, marker="o", markerfacecolor=INK_SECONDARY, markeredgewidth=0, markersize=4,
               label=f"one {comparison.unit}"),
        Line2D([], [], color=SERIES[0], marker="D", markersize=7, linestyle="none", label="mean (95% CI)"),
    ]  # fmt: skip
    pad = legend_above(ax, handles)
    style_axes(ax)
    title(ax, f"{comparison.metric} per {comparison.unit} ({len(M)})", pad=pad)
    return ax


def plot_differences(comparison: Comparison, *, ax: Axes | None = None) -> Axes:
    """Mean difference of every pair with its bootstrap confidence interval, coloured where significant.

    Blue: ``a`` significantly better than ``b``, red: significantly worse (after the comparison's correction),
    grey: no significant difference. The adjusted p-value is written beside each pair.
    """
    pairs = comparison.pairwise
    ax = new_axes(ax, (7, 0.42 * len(pairs) + 1.4))
    ys = np.arange(len(pairs))
    span = max([abs(p.ci_low) for p in pairs] + [abs(p.ci_high) for p in pairs] + [1e-3])
    for y, p in zip(ys, pairs, strict=True):
        favourable = p.mean_difference > 0 if comparison.higher_is_better else p.mean_difference < 0
        colour = (BETTER if favourable else WORSE) if p.significant else INK_SECONDARY
        ax.plot([p.ci_low, p.ci_high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
        ax.scatter([p.mean_difference], [y], s=56, color=colour, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.text(1.12 * span, float(y), f"p = {p.p_adjusted:.2g}", va="center", fontsize="small", color=INK_SECONDARY)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(ys, [f"{p.a} − {p.b}" for p in pairs])
    ax.set_ylim(len(pairs) - 0.4, -0.6)
    ax.set_xlim(-1.1 * span, 1.45 * span)
    pct = round(100 * comparison.confidence)
    ax.set_xlabel(f"difference in {comparison.metric} (mean over {comparison.unit}s, {pct}% bootstrap CI)")
    handles = [
        Line2D([], [], color=BETTER, marker="o", label="significantly better"),
        Line2D([], [], color=WORSE, marker="o", label="significantly worse"),
        Line2D([], [], color=INK_SECONDARY, marker="o", label="not significant"),
    ]
    pad = legend_above(ax, handles, ncols=3)
    style_axes(ax, grid="x")
    title(ax, f"Pairwise differences ({comparison.test}, {comparison.correction})", pad=pad)
    return ax


def _cliques(comparison: Comparison, order: list[str]) -> list[tuple[int, int]]:
    """Maximal runs (in rank order) of methods with no significant difference between any two of them."""
    significant = {frozenset((p.a, p.b)): p.significant for p in comparison.pairwise}
    ranks = comparison.ranks()
    cd = comparison.critical_difference

    def alike(a: str, b: str) -> bool:
        key = frozenset((a, b))
        if key in significant:
            return not significant[key]
        return cd is not None and abs(ranks[a] - ranks[b]) < cd

    runs: list[tuple[int, int]] = []
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and all(alike(order[a], order[j + 1]) for a in range(i, j + 1)):
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in runs):
            runs.append((i, j))
    return runs


def plot_critical_difference(comparison: Comparison, *, ax: Axes | None = None) -> Axes:
    """Critical-difference diagram (Demšar, 2006): methods placed at their mean rank (1 is best).

    Thick bars join methods with no significant difference between any two of them (from the pairwise tests,
    or the Nemenyi critical difference for pairs that were not tested). The bar above the axis is the Nemenyi
    critical difference.
    """
    ranks = comparison.ranks()
    order = list(ranks.index)
    k = len(order)
    half = (k + 1) // 2
    ax = new_axes(ax, (8, 1.2 + 0.32 * half + 0.25 * len(_cliques(comparison, order))))
    lo, hi = 1, max(k, 2)
    pad_x = 0.55 * (hi - lo) + 0.5
    ax.set_xlim(lo - pad_x, hi + pad_x)
    ax.plot([lo, hi], [0, 0], color=INK_SECONDARY, linewidth=1)
    for tick in range(lo, hi + 1):
        ax.plot([tick, tick], [0, 0.08], color=INK_SECONDARY, linewidth=1)
        ax.text(tick, 0.14, str(tick), ha="center", va="bottom", fontsize="small", color=INK_SECONDARY)
    step = 0.3
    for i, m in enumerate(order):
        r = float(ranks[m])
        left = i < half
        level = -(i + 1) * step if left else -(k - i) * step
        x_end = lo - 0.15 * (hi - lo) - 0.1 if left else hi + 0.15 * (hi - lo) + 0.1
        ax.plot([r, r, x_end], [0, level, level], color=INK, linewidth=1)
        ax.text(x_end + (-0.05 if left else 0.05), level, f"{m} ({r:.2f})", ha="right" if left else "left",
                va="center", fontsize="small", color=INK)  # fmt: skip
    for n_bar, (i, j) in enumerate(_cliques(comparison, order)):
        y = -0.1 - 0.1 * n_bar
        ax.plot([float(ranks[order[i]]) - 0.03, float(ranks[order[j]]) + 0.03], [y, y], color=INK, linewidth=3,
                solid_capstyle="round")  # fmt: skip
    cd = comparison.critical_difference
    if cd is not None:
        ax.plot([lo, lo + cd], [0.55, 0.55], color=INK, linewidth=1.5)
        for x in (lo, lo + cd):
            ax.plot([x, x], [0.5, 0.6], color=INK, linewidth=1.5)
        ax.text(lo + cd / 2, 0.65, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize="small", color=INK)
    ax.set_ylim(-(half + 0.6) * step - 0.1 * len(_cliques(comparison, order)), 0.95)
    ax.axis("off")
    title(ax, f"Mean rank by {comparison.metric} over {comparison.n_blocks} {comparison.unit}s")
    return ax
