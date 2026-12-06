"""Continuous recordings: signals over time, the activity timeline, and how much of each activity there is."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy

from har_datasets.core.dataset import HARDataset, Session
from har_datasets.viz.style import (
    INK,
    INK_SECONDARY,
    MUTED,
    SERIES,
    class_styles,
    draw_runs,
    legend_above,
    new_axes,
    style_axes,
)
from har_datasets.viz.style import title as set_title

#: how :func:`plot_session` splits channels into subplots
type Subplots = Literal["sensor", "modality", "placement", "channel"] | None

_FIELDS = ("placement", "modality", "axis")
#: the parts of ``<placement>.<modality>.<axis>`` each kind of subplot is named by
_SUBPLOT_KEYS: dict[str, tuple[str, ...]] = {
    "sensor": ("placement", "modality"),
    "modality": ("modality",),
    "placement": ("placement",),
    "channel": _FIELDS,
}
#: axes of one sensor drawn in one colour: x solid, y dashed, z dotted
_AXIS_STYLES = ("-", "--", ":", "-.")
#: entries per row of the legend under an activity strip
_LEGEND_COLUMNS = 6
#: most points drawn per line by default: longer spans are drawn as min/max envelopes
POINTS = 4000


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


@dataclass(frozen=True)
class _Line:
    index: int
    label: str
    colour: str
    linestyle: str


def _layout(ds: HARDataset, idx: Sequence[int], subplots: Subplots) -> dict[str, list[_Line]]:
    """Subplot titles and the lines in each.

    A title names what its lines share: the grouping, plus any part every channel shares. Each line is labelled by
    the rest of its name and coloured by that label without the axis (the placement, say), with x, y and z told
    apart by line style. When the label is just the axis, the axis gets the colour, the same in every subplot.
    """
    if subplots is not None and subplots not in _SUBPLOT_KEYS:
        raise ValueError(f"subplots={subplots!r}: expected one of {[*_SUBPLOT_KEYS, None]}")
    key = _SUBPLOT_KEYS[subplots] if subplots is not None else ()
    parts = [{f: getattr(ds.channels[i], f) for f in _FIELDS} for i in idx]
    common = {f for f in _FIELDS if len({p[f] for p in parts}) == 1}
    in_title = [f for f in _FIELDS if f in key or f in common]
    in_label = [f for f in _FIELDS if f not in in_title] or ["axis"]
    by_colour = [f for f in in_label if f != "axis"] or ["axis"]
    colours: dict[str, str] = {}
    groups: dict[str, list[_Line]] = {}
    for i, p in zip(idx, parts, strict=True):
        lines = groups.setdefault(".".join(p[f] for f in in_title), [])
        hue = ".".join(p[f] for f in by_colour)
        colour = colours.setdefault(hue, SERIES[len(colours) % len(SERIES)])
        same = sum(line.colour == colour for line in lines)
        linestyle = "-" if by_colour == ["axis"] else _AXIS_STYLES[same % len(_AXIS_STYLES)]
        lines.append(_Line(i, ".".join(p[f] for f in in_label), colour, linestyle))
    return groups


def envelope(y: np.ndarray, points: int | None) -> np.ndarray:
    """Positions of the samples to draw so a line of ``y`` looks the same at the screen's resolution.

    With more than ``points`` samples, ``y`` is cut into ``points / 2`` stretches of equal length (the last may be
    shorter), and each keeps its minimum and its maximum, in time order: every peak and trough survives, and the line
    covers what all the samples would cover at that resolution.

    Args:
        y: The samples.
        points: Most positions returned (None: all of them).

    Returns:
        Sorted sample positions.
    """
    n = len(y)
    if points is None or n <= max(points, 2):
        return np.arange(n)
    width = -(-n // max(points // 2, 1))  # samples per stretch
    stretches = -(-n // width)
    padded = np.concatenate([y, np.repeat(y[-1:], stretches * width - n)]).reshape(stretches, width)
    base = np.arange(stretches) * width
    lo, hi = base + padded.argmin(axis=1), base + padded.argmax(axis=1)
    pairs = np.minimum(np.column_stack([np.minimum(lo, hi), np.maximum(lo, hi)]), n - 1)
    return np.asarray(pairs.ravel(), dtype=np.intp)


def _draw_lines(
    ax: Axes, ds: HARDataset, s: Session, span: tuple[int, int], lines: Sequence[_Line], points: int | None
) -> None:
    """Draw channels of one session over a sample span, with their unit (if they share one) as the y label."""
    a, b = span
    t = np.arange(a, b) / ds.fs
    for line in lines:
        y = s.data[a:b, line.index]
        keep = envelope(y, points)
        ax.plot(t[keep], y[keep], color=line.colour, linestyle=line.linestyle, linewidth=1.2,
                label=line.label)  # fmt: skip
    units = {ds.channels[line.index].unit for line in lines}
    ax.set_ylabel(units.pop() if len(units) == 1 else "value")
    ax.set_xlim(float(t[0]), float(t[-1]))


def plot_signals(
    ds: HARDataset,
    session: int = 0,
    *,
    channels: Sequence[str] | None = None,
    start: float = 0.0,
    duration: float | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    points: int | None = POINTS,
) -> Axes:
    """Channels of one session over time.

    Args:
        ds: The dataset.
        session: Session index.
        channels: Channel names (default: the first three, usually one accelerometer).
        start: Start of the span, in seconds from the session start.
        duration: Length of the span in seconds (default: to the end).
        ax: Axes to draw on (default: a new figure).
        title: Title (default: dataset, subject, session and what the channels share; ``""`` for none).
        points: Most points drawn per line: a longer span is drawn as the minimum and maximum of short stretches
            (see :func:`envelope`), which looks the same and keeps every peak (None: every sample).

    Returns:
        The axes.
    """
    s = ds.sessions[session]
    idx = _channels(ds, channels)
    span = _span(s, ds.fs, start, duration)
    ax = new_axes(ax, (10, 3))
    ((shared, lines),) = _layout(ds, idx, None).items()
    _draw_lines(ax, ds, s, span, lines, points)
    ax.set_xlabel("time (s)")
    pad = legend_above(ax) if len(idx) > 1 else None  # never over the signal
    style_axes(ax)
    if title is None:
        title = " · ".join(t for t in (ds.name, f"subject {s.subject}", f"session {session}", shared) if t)
    set_title(ax, title, pad=pad)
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
    """The activity timeline of one session as a strip of coloured segments (unlabelled stretches in grey).

    On its own figure (no ``ax``), the figure is tall enough for the time axis and the legend below it.
    """
    s = ds.sessions[session]
    a, b = _span(s, ds.fs, start, duration)
    labels = s.labels[a:b].astype(np.int64)
    edges = np.flatnonzero(np.diff(labels)) + 1
    bounds = np.concatenate([[0], edges, [len(labels)]])
    styles = class_styles(ds.classes)
    n_legend = len(np.unique(labels)) if legend else 0  # every class in view, unlabelled as one entry
    rows = -(-n_legend // _LEGEND_COLUMNS)
    ax = new_axes(ax, (10, 0.8 + (0.4 + 0.2 * rows if rows else 0.0)))
    codes = labels[bounds[:-1]]
    names = np.asarray([*ds.classes, ""], dtype=str)[np.where(codes < 0, -1, codes)]  # "": unlabelled (grey)
    seen: dict[str, Patch] = {}
    for name in draw_runs(ax, (a + bounds[:-1]) / ds.fs, (a + bounds[1:]) / ds.fs, names, styles, (0.0, 1.0)):
        if name:
            st = styles[name]
            seen[name] = Patch(facecolor=st.colour, hatch=st.hatch, edgecolor="white", label=name)
        else:
            seen["unlabelled"] = Patch(facecolor=MUTED, label="unlabelled")
    ax.set_xlim(a / ds.fs, b / ds.fs)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    style_axes(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time (s)")
    if legend and seen:
        order = [c for c in (*ds.classes, "unlabelled") if c in seen]
        below = offset_copy(
            ax.transAxes, fig=ax.get_figure(root=True), y=-34, units="points"
        )  # under the ticks and "time (s)"
        ax.legend(
            handles=[seen[c] for c in order], frameon=False, fontsize="small", loc="upper left",
            bbox_to_anchor=(0, 0), bbox_transform=below, ncols=min(len(order), _LEGEND_COLUMNS),
            labelcolor=INK_SECONDARY,
        )  # fmt: skip
    return ax


def plot_session(
    ds: HARDataset,
    session: int = 0,
    *,
    channels: Sequence[str] | None = None,
    subplots: Subplots = "sensor",
    start: float = 0.0,
    duration: float | None = None,
    points: int | None = POINTS,
) -> Figure:
    """The signals of one session, grouped into subplots, above its activity timeline (one shared time axis).

    Args:
        ds: The dataset.
        session: Session index.
        channels: Channel names (default: all of them).
        subplots: How channels are split into subplots, by their name ``<placement>.<modality>.<axis>``:

            * ``"sensor"``: one per placement and modality, e.g. ``wrist_right.acc`` with lines ``x``, ``y``, ``z``;
            * ``"modality"``: one per modality, every placement together, e.g. ``acc`` with ``wrist_right.x``, ...;
            * ``"placement"``: one per placement, every modality together, e.g. ``wrist_right`` with ``acc.x``,
              ``gyro.x``, ... (the y axis reads "value" when units differ);
            * ``"channel"``: one per channel;
            * ``None``: every channel on one plot.

            A subplot's title names what its lines share, and each line is labelled by the rest of its name.
            Lines are coloured by that label without the axis (for ``"modality"``, the placement), and x, y and z
            are told apart by line style; when the label is just the axis, as for ``"sensor"``, the axis gets the
            colour, the same in every subplot.
        start: Start of the span, in seconds from the session start.
        duration: Length of the span in seconds (default: to the end).
        points: Most points drawn per line: a longer span is drawn as the minimum and maximum of short stretches
            (see :func:`envelope`), which looks the same and keeps every peak (None: every sample).

    Returns:
        The figure: one axes per subplot, then the activity timeline.
    """
    import matplotlib.pyplot as plt

    s = ds.sessions[session]
    idx = _channels(ds, ds.channel_names if channels is None else channels)
    span = _span(s, ds.fs, start, duration)
    groups = _layout(ds, idx, subplots)
    n = len(groups)
    fig, axes = plt.subplots(
        n + 1, 1, sharex=True, figsize=(10, 1.5 * n + 1.5), height_ratios=[4] * n + [1], layout="constrained"
    )
    # one legend for the figure when every subplot draws the same lines, else one beside each subplot
    shared = len({tuple((x.label, x.colour, x.linestyle) for x in lines) for lines in groups.values()}) == 1
    for ax, (name, lines) in zip(axes[:-1], groups.items(), strict=True):
        _draw_lines(ax, ds, s, span, lines, points)
        style_axes(ax)
        if len(lines) > 1 and not shared:
            ax.legend(
                frameon=False, fontsize="small", loc="upper left", bbox_to_anchor=(1.01, 1), ncols=-(-len(lines) // 6)
            )  # at most six rows: a legend no taller than its subplot
        set_title(ax, name)
    first_lines = next(iter(groups.values()))
    if shared and len(first_lines) > 1:
        set_title(axes[0], next(iter(groups)), pad=legend_above(axes[0], ncols=8))
    plot_labels(ds, session, start=start, duration=duration, ax=axes[-1])
    fig.suptitle(
        f"{ds.name} · subject {s.subject} · session {session}", x=0.01, ha="left", fontsize="medium", color=INK
    )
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
