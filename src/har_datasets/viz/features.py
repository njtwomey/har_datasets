"""Feature matrices: one feature across classes, and 2D embeddings of all of them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from har_datasets.viz.style import AXIS, INK, INK_SECONDARY, MUTED, SERIES, class_styles, new_axes, style_axes, title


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
