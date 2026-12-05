"""Continuous recordings: signals over time, the activity timeline, and how much of each activity there is."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from har_datasets.core.dataset import HARDataset, Session
from har_datasets.viz.style import INK_SECONDARY, MUTED, SERIES, class_styles, legend_above, new_axes, style_axes
from har_datasets.viz.style import title as set_title


def _span(session: Session, fs: float, start: float, duration: float | None) -> tuple[int, int]:
    a = max(0, round(start * fs))
    b = len(session) if duration is None else min(len(session), a + round(duration * fs))
    if b <= a:
        raise ValueError(f"Empty time span: start={start}s, duration={duration}s, session of {len(session) / fs:.1f}s")
    return a, b


def _channels(ds: HARDataset, channels: Sequence[str] | None) -> list[int]:
    names = list(channels) if channels is not None else list(ds.channel_names[:3])
    missing = sorted(set(names) - set(ds.channel_names))
    if missing:
        raise KeyError(f"Unknown channels {missing}; available: {list(ds.channel_names)}")
    return [ds.channel_names.index(n) for n in names]


def plot_signals(
    ds: HARDataset,
    session: int = 0,
    *,
    channels: Sequence[str] | None = None,
    start: float = 0.0,
    duration: float | None = None,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Channels of one session over time.

    Args:
        ds: The dataset.
        session: Session index.
        channels: Channel names (default: the first three, usually one accelerometer).
        start: Start of the span, in seconds from the session start.
        duration: Length of the span in seconds (default: to the end).
        ax: Axes to draw on (default: a new figure).
        title: Title (default: dataset, subject and session; ``""`` for none).

    Returns:
        The axes.
    """
    s = ds.sessions[session]
    idx = _channels(ds, channels)
    a, b = _span(s, ds.fs, start, duration)
    t = np.arange(a, b) / ds.fs
    ax = new_axes(ax, (10, 3))
    for k, i in enumerate(idx):
        ax.plot(t, s.data[a:b, i], color=SERIES[k % len(SERIES)], linewidth=1.2, label=ds.channel_names[i])
    units = {ds.channels[i].unit for i in idx}
    ax.set_ylabel(units.pop() if len(units) == 1 else "value")
    ax.set_xlabel("time (s)")
    ax.set_xlim(float(t[0]), float(t[-1]))
    pad = legend_above(ax) if len(idx) > 1 else None  # never over the signal
    style_axes(ax)
    set_title(ax, f"{ds.name} · subject {s.subject} · session {session}" if title is None else title, pad=pad)
    return ax


def plot_labels(
    ds: HARDataset,
    session: int = 0,
    *,
    start: float = 0.0,
    duration: float | None = None,
    ax: Axes | None = None,
    legend: bool = True,
) -> Axes:
    """The activity timeline of one session as a strip of coloured segments (unlabelled stretches in grey)."""
    s = ds.sessions[session]
    a, b = _span(s, ds.fs, start, duration)
    labels = s.labels[a:b].astype(np.int64)
    edges = np.flatnonzero(np.diff(labels)) + 1
    bounds = np.concatenate([[0], edges, [len(labels)]])
    styles = class_styles(ds.classes)
    ax = new_axes(ax, (10, 0.8))
    seen: dict[str, Patch] = {}
    for lo, hi in itertools.pairwise(bounds):
        code = int(labels[lo])
        t0, t1 = (a + lo) / ds.fs, (a + hi) / ds.fs
        if code < 0:
            ax.axvspan(t0, t1, facecolor=MUTED, edgecolor="white", linewidth=0)
            seen.setdefault("unlabelled", Patch(facecolor=MUTED, label="unlabelled"))
            continue
        name = ds.classes[code]
        st = styles[name]
        ax.axvspan(t0, t1, facecolor=st.colour, hatch=st.hatch, edgecolor="white", linewidth=0)
        seen.setdefault(name, Patch(facecolor=st.colour, hatch=st.hatch, edgecolor="white", label=name))
    ax.set_xlim(a / ds.fs, b / ds.fs)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    style_axes(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time (s)")
    if legend and seen:
        order = [c for c in (*ds.classes, "unlabelled") if c in seen]
        ax.legend(
            handles=[seen[c] for c in order], frameon=False, fontsize="small", loc="upper left",
            bbox_to_anchor=(0, -0.9), ncols=min(len(order), 6), labelcolor=INK_SECONDARY,
        )  # fmt: skip
    return ax


def plot_session(
    ds: HARDataset,
    session: int = 0,
    *,
    channels: Sequence[str] | None = None,
    start: float = 0.0,
    duration: float | None = None,
) -> Figure:
    """Signals above their activity timeline, sharing the time axis."""
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 4), height_ratios=[5, 1], layout="constrained")
    plot_signals(ds, session, channels=channels, start=start, duration=duration, ax=top)
    top.set_xlabel("")
    plot_labels(ds, session, start=start, duration=duration, ax=bottom)
    return fig


def plot_class_durations(ds: HARDataset, *, unit: str = "min", ax: Axes | None = None) -> Axes:
    """Labelled time per activity (and unlabelled time, in grey), longest at the top.

    Args:
        ds: The dataset.
        unit: ``"s"``, ``"min"`` or ``"h"``.
        ax: Axes to draw on.

    Returns:
        The axes.
    """
    scale = {"s": 1.0, "min": 60.0, "h": 3600.0}[unit]
    d = ds.class_durations() / scale
    d = d[d > 0].sort_values()
    ax = new_axes(ax, (7, 0.3 * len(d) + 1))
    colours = [MUTED if k == "<unlabelled>" else SERIES[0] for k in d.index]
    bars = ax.barh([str(k) for k in d.index], d.to_numpy(), height=0.6, color=colours)
    ax.bar_label(bars, fmt="%.0f" if d.max() >= 100 else "%.1f", padding=3, color=INK_SECONDARY, fontsize="small")
    ax.set_xlabel(f"time ({unit})")
    style_axes(ax, grid="x")
    set_title(ax, f"{ds.name}: time per activity")
    return ax
