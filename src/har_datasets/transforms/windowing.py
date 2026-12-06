"""Segment continuous sessions into windows.

Fixed-length windows come from :func:`make_windows`, multi-scale windows on a ticker from
:func:`make_multiscale_windows`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import BaseModel, ConfigDict, Field

from har_datasets.core.dataset import UNLABELLED, HARDataset
from har_datasets.core.types import FloatArray, IntArray, StrArray
from har_datasets.core.windows import Track, View, Windows
from har_datasets.logging import logger
from har_datasets.transforms._select import require_finite
from har_datasets.transforms.resample import resample_session, resampled_length

#: where multi-scale windows sit relative to their tick (see :func:`make_multiscale_windows`)
type Anchor = Literal["end", "center", "start"]


def make_windows(
    dataset: HARDataset,
    size: float,
    step: float | None = None,
    *,
    label: str = "mode",
    min_purity: float = 0.0,
    keep_unlabelled: bool = False,
) -> Windows:
    """Slide a window of ``size`` seconds with stride ``step`` seconds (default: ``size``, no overlap).

    Windows never cross session boundaries. Each window gets a label by ``label="mode"`` (most
    frequent sample label, including "unlabelled"; a tie goes to the label of the window's centre sample when it is
    one of the tied labels, else to the first of them in ``classes`` order, unlabelled first) or ``label="center"``
    (the label of the centre sample). Windows whose label covers less than ``min_purity`` of the window are
    dropped, as are unlabelled windows unless ``keep_unlabelled`` (their label is then ``""``).

    Every other task of the dataset (such as the room, see :attr:`~har_datasets.core.dataset.HARDataset.tasks`) is
    labelled by the same rule, into ``Windows.tasks``. The target task (the activity, unless
    :meth:`~har_datasets.core.dataset.HARDataset.task` chose another) alone decides which windows are kept: to keep
    those labelled for another task, window ``dataset.task(name)`` (in a flow: the ``Task`` step), or keep
    unlabelled windows and pick the task with :meth:`Windows.task <har_datasets.core.windows.Windows.task>`.
    """
    if label not in {"mode", "center"}:
        raise ValueError("label must be 'mode' or 'center'")
    T = round(size * dataset.fs)
    S = round((step if step is not None else size) * dataset.fs)
    if T < 1 or S < 1:
        raise ValueError(f"Window ({size}s) / step ({step}s) shorter than one sample at {dataset.fs}Hz")

    Xs, codes, subj, sess, start, purity = [], [], [], [], [], []
    task_codes: dict[str, list[np.ndarray]] = {name: [] for name in dataset.tasks}
    task_purity: dict[str, list[FloatArray]] = {name: [] for name in dataset.tasks}
    for i, s in enumerate(dataset.sessions):
        n = (len(s) - T) // S + 1
        if n <= 0:
            continue
        # (n, C, T) view without copying the session
        Xs.append(sliding_window_view(s.data, T, axis=0)[::S][:n])
        first = np.arange(n) * S
        at = None if label == "mode" else first + T // 2
        win_codes, win_purity = _label_windows(s.labels, first, T, len(dataset.classes), at)
        codes.append(win_codes)
        purity.append(win_purity)
        for name, classes in dataset.tasks.items():
            win_codes, win_purity = _label_windows(s.tasks[name], first, T, len(classes), at)
            task_codes[name].append(win_codes)
            task_purity[name].append(win_purity)
        subj.append(np.full(n, s.subject, dtype=object))
        sess.append(np.full(n, i, dtype=np.int32))
        start.append(np.arange(n) * S / dataset.fs)

    if not Xs:
        raise ValueError(f"No session of {dataset.name} is long enough for {size}s windows")

    codes_a = np.concatenate(codes)
    purity_a = np.concatenate(purity)
    keep = purity_a >= min_purity
    if not keep_unlabelled:
        keep &= codes_a != UNLABELLED
    # The one copy we need (of kept windows only), filled session by session from the views.
    offsets = np.cumsum([0, *[len(x) for x in Xs]])
    X = np.empty((int(keep.sum()), len(dataset.channels), T), dtype=np.float32)
    row = 0
    for x, a, b in zip(Xs, offsets[:-1], offsets[1:], strict=True):
        k = keep[a:b]
        m = int(k.sum())
        if m:
            X[row : row + m] = x[k]
            row += m
    logger.debug(
        "{}: {} candidate windows of {} samples, kept {} (min_purity={}, keep_unlabelled={})",
        dataset.name, len(codes_a), T, int(keep.sum()), min_purity, keep_unlabelled,
    )  # fmt: skip
    tasks = {
        name: Track(
            y=_names(classes, np.concatenate(task_codes[name])[keep]),
            purity=np.concatenate(task_purity[name])[keep],
            classes=classes,
        )
        for name, classes in dataset.tasks.items()
    }
    return Windows(
        X=X,
        y=_names(dataset.classes, codes_a[keep]),
        subjects=np.concatenate(subj)[keep].astype(str),
        sessions=np.concatenate(sess)[keep],
        start=np.concatenate(start)[keep],
        purity=purity_a[keep],
        fs=dataset.fs,
        channels=dataset.channels,
        classes=dataset.classes,
        dataset=dataset.name,
        splits=dataset.splits,
        target=dataset.target,
        tasks=tasks,
    )


def _label_windows(
    labels: np.ndarray, first: IntArray, length: int, n_classes: int, at: IntArray | None = None, pad: bool = False
) -> tuple[IntArray, FloatArray]:
    """Label code (-1: unlabelled) and purity of the windows of ``length`` samples starting at samples ``first``.

    With ``at=None``, the most frequent label, unlabelled included; a tie goes to the window's centre sample when its
    label is one of the tied labels (a window half walking, half sitting is labelled by what happens in its middle),
    else to the first of them in class order, unlabelled first. Otherwise, the label of sample ``at`` of each window.
    The purity is the fraction of the window with that label. With ``pad``, samples beyond the session (of windows
    that overhang it) count as unlabelled.
    """
    lab = _gather(labels.astype(np.int16) + 1, first, length, pad, fill=0)  # 0 == unlabelled
    counts = np.stack([(lab == k).sum(axis=1) for k in range(n_classes + 1)], axis=1)
    rows = np.arange(len(lab))
    if at is None:
        centre = lab[:, length // 2].astype(np.int64)
        codes = counts.argmax(axis=1)
        codes = np.where(counts[rows, centre] == counts[rows, codes], centre, codes)
    else:
        codes = labels[at].astype(np.int64) + 1
    purity: FloatArray = counts[rows, codes] / length
    return codes - 1, purity


def _names(classes: Sequence[str], codes: np.ndarray) -> StrArray:
    """Class names of label codes (``""`` for -1, unlabelled)."""
    names: StrArray = np.array(["", *classes], dtype=object)[codes + 1].astype(str)
    return names


class Scale(BaseModel):
    """One time scale of multi-scale windows: a window length and, optionally, its own sampling rate.

    Long context windows rarely need the full rate: ``Scale(size=20, fs=10)`` keeps 200 samples instead of 1000
    at 50 Hz (the signal is low-pass filtered and decimated, as in :func:`~har_datasets.transforms.resample`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    size: float = Field(gt=0, description="Window length in seconds")
    fs: float | None = Field(None, gt=0, description="Sampling rate of this scale (default: the dataset's)")

    @property
    def name(self) -> str:
        """``"<size>s"``, e.g. ``"20s"``."""
        return f"{self.size:g}s"


def _first_index(tick: IntArray, length: int, anchor: Anchor) -> IntArray:
    """Index of the first sample of each window of ``length`` samples anchored at sample ``tick``."""
    if anchor == "end":  # the window ends at (and includes) the tick: only the past
        return tick - length + 1
    if anchor == "center":
        return tick - length // 2
    return tick


def _gather(
    data: np.ndarray, first: IntArray, length: int, pad: bool, fill: float | None = None, out: np.ndarray | None = None
) -> np.ndarray:
    """``data[first[i] : first[i] + length]`` for every i, stacked (as ``(n, channels, length)`` for 2D data).

    With ``pad``, windows may overhang the session: missing samples repeat the edge value (or are ``fill``).
    With ``out``, the windows are written into it (and it is returned).
    """
    if pad:
        widths = [(length, length)] + [(0, 0)] * (data.ndim - 1)
        if fill is None:
            data = np.pad(data, widths, mode="edge")
        else:
            data = np.pad(data, widths, mode="constant", constant_values=fill)
        first = first + length
    windows = sliding_window_view(data, length, axis=0)
    if out is None:
        return np.asarray(windows[first])
    out[...] = windows[first]
    return out


@dataclass(frozen=True)
class _Plan:
    """Resolved scales: names, rates and lengths (in samples), and which one labels the ticks."""

    names: list[str]
    rates: list[float]
    lengths: list[int]
    primary: int
    label_len: int


def _plan(dataset: HARDataset, scales: Sequence[Scale | float], label_scale: str | None) -> _Plan:
    specs = [s if isinstance(s, Scale) else Scale(size=float(s)) for s in scales]
    names = [s.name for s in specs]
    if not specs or len(set(names)) != len(names):
        raise ValueError(f"Scales must be non-empty and distinct, got {names}")
    if label_scale is not None and label_scale not in names:
        raise ValueError(f"label_scale {label_scale!r} is not one of {names}")
    primary = min(range(len(specs)), key=lambda j: specs[j].size) if label_scale is None else names.index(label_scale)
    rates = [s.fs or dataset.fs for s in specs]
    lengths = [round(s.size * f) for s, f in zip(specs, rates, strict=True)]
    if min(lengths) < 1:
        raise ValueError(f"Scales {names} include one shorter than a sample")
    return _Plan(names, rates, lengths, primary, round(specs[primary].size * dataset.fs))


def _cut(
    dataset: HARDataset, plan: _Plan, kept_ticks: Sequence[tuple[int, list[IntArray]]], binary: list[int], pad: bool
) -> list[np.ndarray]:
    """Every scale's windows, ``(ticks, channels, length)`` float32 arrays.

    The windows are written straight into their arrays, one session (resampled once per rate) at a time, so the
    peak memory is the result and one session's copies.

    Args:
        dataset: The sessions.
        plan: The scales.
        kept_ticks: ``(session index, first samples of each scale's windows)`` for every session with kept ticks.
        binary: Indices of binary channels (resampled by the nearest sample).
        pad: Whether windows may overhang their session.
    """
    n = sum(len(firsts[0]) for _, firsts in kept_ticks)
    stacked = [np.empty((n, len(dataset.channels), length), dtype=np.float32) for length in plan.lengths]
    row = 0
    for i, firsts in kept_ticks:
        data = dataset.sessions[i].data
        resampled = {f: resample_session(data, dataset.fs, f, binary)[0] for f in set(plan.rates)}
        m = len(firsts[0])
        for j, (f, length) in enumerate(zip(plan.rates, plan.lengths, strict=True)):
            _gather(resampled[f], firsts[j], length, pad, out=stacked[j][row : row + m])
        row += m
    return stacked


def make_multiscale_windows(
    dataset: HARDataset,
    every: float,
    scales: Sequence[Scale | float],
    *,
    anchor: Anchor = "end",
    label: Literal["mode", "anchor"] = "mode",
    label_scale: str | None = None,
    min_purity: float = 0.0,
    pad: bool = False,
    keep_unlabelled: bool = False,
) -> Windows:
    """Windows of several lengths anchored to a common ticker.

    A tick fires every ``every`` seconds from the start of each session. At every tick, one window per scale is
    cut, all anchored at the tick: with ``anchor="end"`` (default) each window ends at the tick, so a 1 s, a 5 s
    and a 20 s window see the last second, the last five and the last twenty: fast and slow context for the
    same moment, using only the past. ``"center"`` centres them on the tick, ``"start"`` starts them there.

    The label of a tick comes from the window of ``label_scale`` (default: the shortest scale): its most frequent
    sample label (``label="mode"``, ties broken as in :func:`make_windows`, by the label window's centre sample) or
    the label at the tick itself (``"anchor"``). That scale becomes ``X`` of the result; the others are its
    ``views`` (see :class:`~har_datasets.core.windows.Windows`). Every other task of the dataset is labelled the same
    way, into ``Windows.tasks``; the target task alone decides which ticks are kept (as in :func:`make_windows`).

    Args:
        dataset: Input sessions.
        every: Tick period in seconds (the stride between consecutive rows).
        scales: Window lengths in seconds, or :class:`Scale` objects to also set a per-scale sampling rate (the
            sessions are then resampled as by :func:`~har_datasets.transforms.resample`: binary channels keep the
            nearest sample, so they stay 0 or 1).
        anchor: Where windows sit relative to their tick.
        label: How a tick is labelled from its label window.
        label_scale: Name (``"5s"``) of the scale whose window gives the label; default the shortest.
        min_purity: Drop ticks whose label covers less than this fraction of the label window.
        pad: Keep ticks whose windows overhang the session (repeating its edge values) instead of dropping them,
            e.g. the first 20 s of every session for an end-aligned 20 s scale.
        keep_unlabelled: Keep unlabelled ticks (their label is then ``""``).

    Returns:
        Multi-scale windows, one row per kept tick.

    Raises:
        ValueError: On empty, duplicate or too short scales, an unknown ``label_scale``, if no tick is kept, or if
            a scale has its own rate and a signal has non-finite values (fill them first with
            :func:`~har_datasets.transforms.interpolate_missing`).
    """
    if label not in {"mode", "anchor"}:
        raise ValueError("label must be 'mode' or 'anchor'")
    plan = _plan(dataset, scales, label_scale)
    binary = [i for i, c in enumerate(dataset.channels) if c.kind == "binary"]
    if any(f != dataset.fs for f in plan.rates):
        signals = [i for i in range(len(dataset.channels)) if i not in binary]
        require_finite(dataset, signals, "multi-scale windows with their own rate")
    p = plan.primary
    lengths = [plan.label_len, *plan.lengths]  # the label window, then one per scale
    kept_ticks: list[tuple[int, list[IntArray]]] = []  # per session: (index, first samples of each scale's windows)
    codes, purity, subj, sess, start = [], [], [], [], []
    task_codes: dict[str, list[np.ndarray]] = {name: [] for name in dataset.tasks}
    task_purity: dict[str, list[np.ndarray]] = {name: [] for name in dataset.tasks}
    offsets = np.zeros(len(plan.names))
    for i, s in enumerate(dataset.sessions):  # which ticks to keep, and their labels
        ticks = np.arange(int(np.floor((len(s) - 1) / dataset.fs / every + 1e-9)) + 1) * every
        at = np.round(ticks * dataset.fs).astype(np.int64)
        firsts = [_first_index(at, plan.label_len, anchor)]
        bounds = [len(s)]
        for f, length in zip(plan.rates, plan.lengths, strict=True):
            firsts.append(_first_index(np.round(ticks * f).astype(np.int64), length, anchor))
            bounds.append(resampled_length(len(s), dataset.fs, f))
        valid = np.ones(len(ticks), dtype=bool)
        if not pad:
            for first, length, bound in zip(firsts, lengths, bounds, strict=True):
                valid &= (first >= 0) & (first + length <= bound)
        idx = np.flatnonzero(valid)
        by_anchor = None if label == "mode" else at[idx]
        tick_codes, tick_purity = _label_windows(
            s.labels, firsts[0][idx], plan.label_len, len(dataset.classes), by_anchor, pad
        )
        keep = (tick_purity >= min_purity) & (keep_unlabelled | (tick_codes != -1))
        kept = idx[keep]
        if len(kept) == 0:
            continue
        kept_ticks.append((i, [first[kept] for first in firsts[1:]]))
        t0 = firsts[p + 1][kept] / plan.rates[p]
        for j, f in enumerate(plan.rates):
            offsets[j] += (firsts[j + 1][kept] / f - t0).sum()
        codes.append(tick_codes[keep])
        purity.append(tick_purity[keep])
        for name, classes in dataset.tasks.items():
            task_tick_codes, task_tick_purity = _label_windows(
                s.tasks[name], firsts[0][kept], plan.label_len, len(classes), None if label == "mode" else at[kept], pad
            )
            task_codes[name].append(task_tick_codes)
            task_purity[name].append(task_tick_purity)
        subj.append(np.full(len(kept), s.subject, dtype=object))
        sess.append(np.full(len(kept), i, dtype=np.int32))
        start.append(t0)

    n = sum(len(c) for c in codes)
    if n == 0:
        raise ValueError(f"No tick of {dataset.name} has complete, labelled windows at scales {plan.names}")
    logger.debug("{}: {} ticks every {}s, windows {} ({}-anchored)", dataset.name, n, every, plan.names, anchor)
    stacked = _cut(dataset, plan, kept_ticks, binary, pad)
    tasks = {
        name: Track(y=_names(classes, np.concatenate(task_codes[name])), purity=np.concatenate(task_purity[name]),
                    classes=classes)
        for name, classes in dataset.tasks.items()
    }  # fmt: skip
    return Windows(
        X=stacked[p],
        y=_names(dataset.classes, np.concatenate(codes)),
        subjects=np.concatenate(subj).astype(str),
        sessions=np.concatenate(sess),
        start=np.concatenate(start),
        purity=np.concatenate(purity),
        fs=plan.rates[p],
        channels=dataset.channels,
        classes=dataset.classes,
        dataset=dataset.name,
        splits=dataset.splits,
        scale=plan.names[p],
        views={
            name: View(X=stacked[j], fs=plan.rates[j], offset=float(offsets[j] / n))
            for j, name in enumerate(plan.names)
            if j != p
        },
        target=dataset.target,
        tasks=tasks,
    )
