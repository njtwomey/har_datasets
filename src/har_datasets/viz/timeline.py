"""Predictions over time: the true activity and each method's predictions, one strip each."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from har_datasets.core.sequences import typical_step
from har_datasets.evaluation.runner import Evaluation
from har_datasets.evaluation.timeline import runs
from har_datasets.viz.style import INK_SECONDARY, MUTED, class_styles, legend_above, new_axes, style_axes, title


def plot_timeline(
    results: Evaluation | Mapping[str, Evaluation],
    subject: str | None = None,
    session: int | None = None,
    *,
    start: float | None = None,
    end: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """True labels and predictions of one recording, as strips of colour over time.

    Each window is drawn from its start for one step (the time between windows), so overlapping windows tile the
    time axis; missing windows leave gaps.

    Args:
        results: One evaluation, or several by name (one strip each, in order), all including the recording.
        subject: Subject of the recording (default: the subject with the most windows in the first result).
        session: Session of that subject (default: its longest).
        start: Start of the time span to show, in seconds.
        end: End of the time span to show, in seconds.
        ax: Axes to draw on.

    Returns:
        The axes.

    Raises:
        KeyError: If a result has no windows of that recording.
    """
    named = {"predicted": results} if isinstance(results, Evaluation) else dict(results)
    first = next(iter(named.values())).predictions
    if subject is None:
        subject = str(first["subject"].value_counts().idxmax())
    if session is None:
        counts = first.loc[first["subject"].astype(str) == subject, "session"].value_counts()
        session = int(np.asarray(counts.index)[0])
    classes = list(next(iter(named.values())).classes)
    styles = class_styles(classes)
    rows: list[tuple[str, np.ndarray, np.ndarray]] = []
    for i, (name, result) in enumerate(named.items()):
        df = result.predictions
        part = df[(df["subject"].astype(str) == subject) & (df["session"] == session)].sort_values("start")
        if start is not None:
            part = part[part["start"] >= start]
        if end is not None:
            part = part[part["start"] < end]
        if part.empty:
            raise KeyError(f"{name}: no windows of subject {subject!r}, session {session} in this span")
        if i == 0:
            rows.append(("true", part["start"].to_numpy(), part["y_true"].to_numpy().astype(str)))
        rows.append((name, part["start"].to_numpy(), part["y_pred"].to_numpy().astype(str)))
    times = rows[0][1]
    step = typical_step(np.zeros(len(times), dtype=np.intp), times) or 1.0
    ax = new_axes(ax, (11, 0.55 * len(rows) + 1.6))
    seen: list[str] = []
    for y, (_, t, labels) in enumerate(rows):
        breaks = np.r_[0, np.cumsum(np.diff(t) > 1.5 * step)]  # a gap starts a new run
        s, e, lab = runs(labels, breaks)
        for a, b, c in zip(s, e, lab, strict=True):
            st = styles.get(str(c))
            x0, x1 = t[a] / 60, (t[b - 1] + step) / 60
            ax.broken_barh([(x0, x1 - x0)], (y - 0.38, 0.76), facecolors=st.colour if st else MUTED,
                           hatch=st.hatch if st else "", edgecolor="white", linewidth=0.3)  # fmt: skip
            if str(c) not in seen:
                seen.append(str(c))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel("time (minutes)")
    handles = [Patch(facecolor=styles[c].colour, hatch=styles[c].hatch, label=c) for c in classes if c in seen]
    pad = legend_above(ax, handles, ncols=min(6, max(1, len(handles))))
    style_axes(ax, grid=None)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    title(ax, f"Subject {subject}, session {session}", pad=pad)
    ax.yaxis.label.set_color(INK_SECONDARY)
    return ax
