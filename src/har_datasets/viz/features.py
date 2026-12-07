"""Feature matrices: one feature across classes, the most separating ones side by side, and 2D embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from har_datasets.viz.style import (
    AXIS,
    GRID,
    INK,
    INK_SECONDARY,
    MUTED,
    SERIES,
    class_styles,
    legend_above,
    new_axes,
    style_axes,
    title,
)

#: line styles that keep classes 9-32 distinct in line plots once the hues repeat (as hatches do for areas)
_DASHES: tuple[Literal["-", "--", ":", "-."], ...] = ("-", "--", ":", "-.")


def plot_feature_by_class(
    F: ArrayLike,
    names: Sequence[str],
    y: ArrayLike,
    feature: str,
    *,
    classes: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Distribution of one feature per class (box: quartiles, whiskers: 1.5 IQR; outliers hidden).

    Args:
        F: Feature matrix ``(n_windows, n_features)``.
        names: Column names of ``F``.
        y: Labels.
        feature: The column to plot.
        classes: Class order (default: sorted labels).
        ax: Axes to draw on.

    Returns:
        The axes.
    """
    F_arr, y_arr = np.asarray(F), np.asarray(y).astype(str)
    j = list(names).index(feature)
    order = list(classes) if classes is not None else sorted(set(y_arr.tolist()))
    ax = new_axes(ax, (7, 0.35 * len(order) + 1))
    ax.boxplot(
        [F_arr[y_arr == c, j] for c in order], orientation="horizontal", tick_labels=order, showfliers=False,
        patch_artist=True, widths=0.6,
        boxprops={"facecolor": "#cce3fd", "edgecolor": SERIES[0], "linewidth": 1},
        medianprops={"color": INK, "linewidth": 2}, whiskerprops={"color": AXIS}, capprops={"color": AXIS},
    )  # fmt: skip
    ax.invert_yaxis()
    ax.set_xlabel("value")
    style_axes(ax, grid="x")
    title(ax, feature)
    return ax


def _ranks(column: np.ndarray) -> np.ndarray:
    """Each value's rank among the column's values, from 0 (lowest) to 1 (highest); ties share their mean rank."""
    from scipy.stats import rankdata

    n = len(column)
    return np.asarray((rankdata(column) - 1) / max(n - 1, 1))


def separating_features(
    F: ArrayLike, names: Sequence[str], y: ArrayLike, *, top: int = 10, max_corr: float = 0.9
) -> pd.Series:
    """The features that best separate the classes, one at a time, without near-copies of each other.

    Features are ranked by their ANOVA F statistic (the spread of the class means over the spread within classes).
    Going down that ranking, a feature is skipped when its rank correlation with one already chosen is above
    ``max_corr`` in magnitude (such as the same statistic of another axis of one sensor), until ``top`` are chosen.
    Constant and non-finite columns are left out.

    Args:
        F: Feature matrix ``(n_windows, n_features)``.
        names: Column names of ``F``.
        y: Labels.
        top: How many features to choose.
        max_corr: Largest rank correlation allowed between two chosen features (1: no limit).

    Returns:
        The F statistic of each chosen feature, indexed by name, most separating first.
    """
    from sklearn.feature_selection import f_classif

    F_arr, y_arr = np.asarray(F, dtype=np.float64), np.asarray(y).astype(str)
    usable = np.isfinite(F_arr).all(axis=0) & (np.nanstd(F_arr, axis=0) > 0)
    columns = np.flatnonzero(usable)
    if not len(columns) or len(set(y_arr.tolist())) < 2:
        return pd.Series(dtype=np.float64)
    scores = np.nan_to_num(f_classif(F_arr[:, columns], y_arr)[0])
    chosen: list[int] = []
    kept: list[np.ndarray] = []  # standardised ranks of the chosen columns
    for k in np.argsort(-scores, kind="stable"):
        r = _ranks(F_arr[:, columns[k]])
        z = (r - r.mean()) / r.std()
        if any(abs(float(z @ other)) / len(z) > max_corr for other in kept):
            continue
        chosen.append(int(k))
        kept.append(z)
        if len(chosen) == top:
            break
    return pd.Series(scores[chosen], index=[names[columns[k]] for k in chosen], name="F")


def _axis_label(name: str, drop_family: bool) -> str:
    """A feature name as short lines: ``family__channel__statistic`` as the statistic over the channel."""
    parts = name.split("__")
    if len(parts) < 3:
        return name.replace("__", "\n")
    family, rest = parts[0], parts[1:]
    # family__channel__statistic: the statistic first; anything else (corr__a__b), part by part
    lines = [rest[1], rest[0]] if len(rest) == 2 else rest
    return "\n".join(lines if drop_family else [*lines, f"({family})"])


def plot_parallel(
    F: ArrayLike,
    names: Sequence[str],
    y: ArrayLike,
    *,
    features: Sequence[str] | None = None,
    top: int = 10,
    max_corr: float = 0.9,
    classes: Sequence[str] | None = None,
    lines: int = 30,
    random_state: int = 0,
    heading: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Parallel coordinates of the features that best separate the classes (see :func:`separating_features`).

    Every feature is put on one scale, its rank among all windows (0: the lowest value, 1: the highest), so units and
    heavy tails do not matter. Each class is drawn as the line through its medians over a band from its 25th to its
    75th percentile, with a few of its windows faintly behind. Where the bands of two classes do not overlap, that
    feature tells them apart.

    Args:
        F: Feature matrix ``(n_windows, n_features)``.
        names: Column names of ``F`` (``family__channel__statistic``, as feature extraction names them).
        y: Labels.
        features: The columns to draw, in order; by default the ``top`` most separating ones.
        top: How many features to choose when ``features`` is not given.
        max_corr: Largest rank correlation between two chosen features (see :func:`separating_features`).
        classes: Class order and colours (pass the dataset's classes to keep colours stable).
        lines: Windows drawn faintly per class (0: none).
        random_state: Seed for choosing those windows.
        heading: The title (default: what is drawn).
        ax: Axes to draw on.

    Returns:
        The axes.

    Raises:
        ValueError: If no column can be drawn (all constant or not finite).
    """
    from matplotlib.lines import Line2D

    F_arr, y_arr = np.asarray(F, dtype=np.float64), np.asarray(y).astype(str)
    chosen = list(features) if features is not None else list(separating_features(F_arr, names, y_arr, top=top,
                                                                                  max_corr=max_corr).index)  # fmt: skip
    if not chosen:
        raise ValueError("No feature separates the classes: every column is constant or not finite")
    index = {n: i for i, n in enumerate(names)}
    R = np.stack([_ranks(F_arr[:, index[n]]) for n in chosen], axis=1)
    present = set(y_arr.tolist())
    order = [c for c in (classes if classes is not None else sorted(present)) if c in present]
    styles = class_styles(list(classes) if classes is not None else order)
    ax = new_axes(ax, (max(7.0, 1.05 * len(chosen) + 1.5), 4.2))
    x = np.arange(len(chosen))
    rng = np.random.default_rng(random_state)
    for k in x:
        ax.axvline(float(k), color=GRID, linewidth=1, zorder=0)
    handles = []
    for c in order:
        rows = R[y_arr == c]
        colour = styles[c].colour
        dash = _DASHES[(order.index(c) if classes is None else list(classes).index(c)) // len(SERIES) % len(_DASHES)]
        if lines:
            some = rows[rng.choice(len(rows), min(lines, len(rows)), replace=False)]
            ax.plot(x, some.T, color=colour, alpha=0.08, linewidth=0.6, zorder=1)
        lo, mid, hi = np.percentile(rows, [25, 50, 75], axis=0)
        ax.fill_between(x, lo, hi, color=colour, alpha=0.16, linewidth=0, zorder=2)
        ax.plot(x, mid, color=colour, linewidth=2, linestyle=dash, marker="o", markersize=4, zorder=3)
        handles.append(Line2D([], [], color=colour, linewidth=2, linestyle=dash, label=f"{c} ({len(rows)})"))
    families = {n.split("__")[0] for n in chosen}
    ax.set_xticks(x, [_axis_label(n, drop_family=len(families) == 1) for n in chosen], fontsize="x-small")
    ax.set_xlim(-0.3, len(chosen) - 0.7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("rank among all windows")
    style_axes(ax, grid=None)
    pad = legend_above(ax, handles, ncols=4)
    title(ax, heading or "Class medians and middle halves, most separating feature first", pad=pad)
    return ax


def embed(F: ArrayLike, method: Literal["pca", "tsne"] = "pca", *, random_state: int = 0) -> np.ndarray:
    """2D embedding of standardised features (PCA, or t-SNE for non-linear structure)."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    Z = StandardScaler().fit_transform(np.asarray(F, dtype=np.float64))
    if method == "pca":
        return np.asarray(PCA(n_components=2, random_state=random_state).fit_transform(Z))
    return np.asarray(TSNE(n_components=2, random_state=random_state, init="pca").fit_transform(Z))


def plot_embedding(
    F: ArrayLike,
    y: ArrayLike,
    *,
    method: Literal["pca", "tsne"] = "pca",
    classes: Sequence[str] | None = None,
    max_points: int = 5000,
    random_state: int = 0,
) -> Figure:
    """Windows in a 2D embedding of their features.

    With up to three classes they share one panel, coloured by class. With more, colour can no longer tell
    them apart in a scatter, so there is one small panel per class: that class in blue over everything else in
    grey (same axes everywhere).

    Args:
        F: Feature matrix.
        y: Labels.
        method: ``"pca"`` or ``"tsne"``.
        classes: Class order and colours (pass the dataset's classes to keep colours stable).
        max_points: Subsample to at most this many windows.
        random_state: Seed for subsampling and the embedding.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt

    F_arr, y_arr = np.asarray(F), np.asarray(y).astype(str)
    rng = np.random.default_rng(random_state)
    if len(y_arr) > max_points:
        keep = np.sort(rng.choice(len(y_arr), max_points, replace=False))
        F_arr, y_arr = F_arr[keep], y_arr[keep]
    Z = embed(F_arr, method, random_state=random_state)
    present = set(y_arr.tolist())
    order = [c for c in (classes if classes is not None else sorted(present)) if c in present]
    axis_names = ("PC 1", "PC 2") if method == "pca" else ("t-SNE 1", "t-SNE 2")
    if len(order) <= 3:
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        styles = class_styles(list(classes) if classes is not None else order)
        for c in order:
            m = y_arr == c
            ax.scatter(Z[m, 0], Z[m, 1], s=10, color=styles[c].colour, alpha=0.6, linewidths=0, label=c)
        ax.legend(frameon=False, fontsize="small", markerscale=2)
        ax.set_xlabel(axis_names[0])
        ax.set_ylabel(axis_names[1])
        style_axes(ax, grid=None)
        return fig
    ncols = min(4, len(order))
    nrows = -(-len(order) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.6 * ncols, 2.4 * nrows), sharex=True, sharey=True, layout="constrained",
        squeeze=False,
    )  # fmt: skip
    for k, ax in enumerate(axes.flat):
        if k >= len(order):
            ax.set_visible(False)
            continue
        m = y_arr == order[k]
        ax.scatter(Z[~m, 0], Z[~m, 1], s=3, color=MUTED, linewidths=0)
        ax.scatter(Z[m, 0], Z[m, 1], s=4, color=SERIES[0], alpha=0.7, linewidths=0)
        ax.set_title(f"{order[k]} ({int(m.sum())})", fontsize="small", color=INK_SECONDARY)
        ax.set_xticks([])
        ax.set_yticks([])
        style_axes(ax, grid=None)
    fig.suptitle(f"Windows in a {method.upper()} embedding of their features, one panel per activity",
                 x=0.01, ha="left", fontsize="medium", color=INK)  # fmt: skip
    return fig
