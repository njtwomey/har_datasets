"""Windows, including every time scale of multi-scale (ticker) windows on one time axis."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure

from har_datasets.core.windows import Windows
from har_datasets.viz.style import GRID, INK, SERIES, style_axes


def plot_window(windows: Windows, index: int, *, channels: Sequence[str] | None = None) -> Figure:
    """One row of windows: every time scale stacked on a shared time axis (seconds into the session).

    The label window (that of ``X``) is shaded on every scale, so with end-aligned multi-scale windows you see the
    last second inside the last five and the last twenty.

    Args:
        windows: Plain or multi-scale windows.
        index: Row to draw.
        channels: Channel names (default: the first three).

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt

    names = list(channels) if channels is not None else list(windows.channel_names[:3])
    idx = [windows.channel_names.index(n) for n in names]
    scales = windows.scales
    fig, axes = plt.subplots(
        len(scales), 1, sharex=True, figsize=(9, 1.7 * len(scales) + 0.8), layout="constrained", squeeze=False
    )
    t_label = float(windows.start[index])
    t_label_end = t_label + windows.n_timesteps / windows.fs
    for ax, scale in zip(axes[:, 0], scales, strict=True):
        if scale == windows.scale:
            X, fs, offset = windows.X, windows.fs, 0.0
        else:
            view = windows.views[scale]
            X, fs, offset = view.X, view.fs, view.offset
        t = t_label + offset + np.arange(X.shape[2]) / fs
        if len(scales) > 1:
            ax.axvspan(t_label, t_label_end, facecolor=GRID, edgecolor="none", zorder=0)
        for k, i in enumerate(idx):
            ax.plot(t, X[index, i], color=SERIES[k % len(SERIES)], linewidth=1.2, label=names[k])
        ax.set_ylabel(f"{scale}\n({fs:g} Hz)" if scale else windows.channels[idx[0]].unit)
        style_axes(ax)
    if len(idx) > 1:  # above the top panel, right-aligned: never over the signal
        axes[0, 0].legend(frameon=False, fontsize="small", loc="lower right", bbox_to_anchor=(1, 1),
                          ncols=min(len(idx), 4), borderaxespad=0.2)  # fmt: skip
    axes[-1, 0].set_xlabel("time in session (s)")
    fig.suptitle(
        f"{windows.dataset} · {windows.y[index]} · subject {windows.subjects[index]} · "
        f"window ends at {t_label_end:.1f} s",
        x=0.01, ha="left", fontsize="medium", color=INK,
    )  # fmt: skip
    return fig
