"""Segment continuous sessions into windows.

Fixed-length windows come from :func:`make_windows`, multi-scale windows on a ticker from
:func:`make_multiscale_windows`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import BaseModel, ConfigDict, Field
from scipy.signal import resample_poly

from har_datasets.core.dataset import UNLABELLED, HARDataset
from har_datasets.core.types import FloatArray, IntArray, StrArray
from har_datasets.core.windows import Track, View, Windows
from har_datasets.logging import logger

type Align = Literal["end", "center", "start"]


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
    frequent sample label, including "unlabelled") or ``label="center"``. Windows whose dominant label
    covers less than ``min_purity`` of the window are dropped, as are unlabelled windows unless
    ``keep_unlabelled`` (their label is then ``""``).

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
        win_codes, win_purity = _label_windows(s.labels, T, S, n, len(dataset.classes), label)
        codes.append(win_codes)
        purity.append(win_purity)
        for name, classes in dataset.tasks.items():
            win_codes, win_purity = _label_windows(s.tasks[name], T, S, n, len(classes), label)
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
    labels: np.ndarray, T: int, S: int, n: int, n_classes: int, label: str
) -> tuple[np.ndarray, FloatArray]:
    """Label code (-1: unlabelled) and purity of the first ``n`` windows of ``T`` samples, one every ``S``."""
    lab = sliding_window_view(labels, T)[::S][:n].astype(np.int16) + 1  # 0 == unlabelled
    counts = np.stack([(lab == k).sum(axis=1) for k in range(n_classes + 1)], axis=1)
    codes = counts.argmax(axis=1) if label == "mode" else lab[:, T // 2]
    return codes - 1, counts[np.arange(n), codes] / T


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


def _first_index(anchor: IntArray, length: int, align: Align) -> IntArray:
    """Index of the first sample of each window of ``length`` samples anchored at sample ``anchor``."""
    if align == "end":  # the window ends at (and includes) the anchor: only the past
        return anchor - length + 1
    if align == "center":
        return anchor - length // 2
    return anchor


def _resample_session(data: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if fs_out == fs_in:
        return data
    ratio = (Fraction(str(fs_out)) / Fraction(str(fs_in))).limit_denominator(1000)
    out = resample_poly(data.astype(np.float64), ratio.numerator, ratio.denominator, axis=0, padtype="line")
    return np.asarray(out, dtype=np.float32)


def _gather(data: np.ndarray, first: IntArray, length: int, pad: bool, fill: float | None = None) -> np.ndarray:
    """``data[first[i] : first[i] + length]`` for every i, stacked (as ``(n, channels, length)`` for 2D data).

    With ``pad``, windows may overhang the session: missing samples repeat the edge value (or are ``fill``).
    """
    if pad:
        widths = [(length, length)] + [(0, 0)] * (data.ndim - 1)
        if fill is None:
            data = np.pad(data, widths, mode="edge")
        else:
            data = np.pad(data, widths, mode="constant", constant_values=fill)
        first = first + length
    return np.asarray(sliding_window_view(data, length, axis=0)[first])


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


def _label_ticks(
    labels: np.ndarray, anchor: IntArray, first: IntArray, length: int, n_classes: int, label: str, pad: bool
) -> tuple[IntArray, np.ndarray]:
    """Label code (0 == unlabelled, else class index + 1) and purity of every tick's label window."""
    lab = _gather(labels.astype(np.int64) + 1, first, length, pad, fill=0)
    counts = np.stack([(lab == k).sum(axis=1) for k in range(n_classes + 1)], axis=1)
    codes = counts.argmax(axis=1) if label == "mode" else labels[anchor].astype(np.int64) + 1
    return codes, counts[np.arange(len(lab)), codes] / length


def make_multiscale_windows(
    dataset: HARDataset,
    every: float,
    scales: Sequence[Scale | float],
    *,
    align: Align = "end",
    label: Literal["mode", "anchor"] = "mode",
    label_scale: str | None = None,
    min_purity: float = 0.0,
    pad: bool = False,
    keep_unlabelled: bool = False,
) -> Windows:
    """Windows of several lengths anchored to a common ticker.

    A tick fires every ``every`` seconds from the start of each session. At every tick, one window per scale is
    cut, all anchored at the tick: with ``align="end"`` (default) each window ends at the tick, so a 1 s, a 5 s
    and a 20 s window see the last second, the last five and the last twenty: fast and slow context for the
    same moment, using only the past. ``"center"`` centres them on the tick, ``"start"`` starts them there.

    The label of a tick comes from the window of ``label_scale`` (default: the shortest scale): its most frequent
    sample label (``label="mode"``) or the label at the tick itself (``"anchor"``). That scale becomes ``X`` of
    the result; the others are its ``views`` (see :class:`~har_datasets.core.windows.Windows`). Every other task of
    the dataset is labelled the same way, into ``Windows.tasks``; the target task alone decides which ticks are kept
    (as in :func:`make_windows`).

    Args:
        dataset: Input sessions.
        every: Tick period in seconds (the stride between consecutive rows).
        scales: Window lengths in seconds, or :class:`Scale` objects to also set a per-scale sampling rate.
        align: Where windows sit relative to their tick.
        label: How a tick is labelled from its label window.
        label_scale: Name (``"5s"``) of the scale whose window gives the label; default the shortest.
        min_purity: Drop ticks whose label covers less than this fraction of the label window.
        pad: Keep ticks whose windows overhang the session (repeating its edge values) instead of dropping them,
            e.g. the first 20 s of every session for an end-aligned 20 s scale.
        keep_unlabelled: Keep unlabelled ticks (their label is then ``""``).

    Returns:
        Multi-scale windows, one row per kept tick.

    Raises:
        ValueError: On empty, duplicate or too short scales, an unknown ``label_scale``, or if no tick is kept.
    """
    if label not in {"mode", "anchor"}:
        raise ValueError("label must be 'mode' or 'anchor'")
    plan = _plan(dataset, scales, label_scale)
    p = plan.primary
    Xs: list[list[np.ndarray]] = [[] for _ in plan.names]
    codes, purity, subj, sess, start = [], [], [], [], []
    task_codes: dict[str, list[np.ndarray]] = {name: [] for name in dataset.tasks}
    task_purity: dict[str, list[np.ndarray]] = {name: [] for name in dataset.tasks}
    offsets = np.zeros(len(plan.names))
    for i, s in enumerate(dataset.sessions):
        ticks = np.arange(int(np.floor((len(s) - 1) / dataset.fs / every + 1e-9)) + 1) * every
        anchor = np.round(ticks * dataset.fs).astype(np.int64)
        resampled = {f: _resample_session(s.data, dataset.fs, f) for f in set(plan.rates)}
        firsts = [_first_index(anchor, plan.label_len, align)]  # the label window, then one per scale
        bounds = [len(s)]
        for f, length in zip(plan.rates, plan.lengths, strict=True):
            firsts.append(_first_index(np.round(ticks * f).astype(np.int64), length, align))
            bounds.append(len(resampled[f]))
        valid = np.ones(len(ticks), dtype=bool)
        if not pad:
            for first, length, bound in zip(firsts, [plan.label_len, *plan.lengths], bounds, strict=True):
                valid &= (first >= 0) & (first + length <= bound)
        idx = np.flatnonzero(valid)
        tick_codes, tick_purity = _label_ticks(
            s.labels, anchor[idx], firsts[0][idx], plan.label_len, len(dataset.classes), label, pad
        )
        keep = (tick_purity >= min_purity) & (keep_unlabelled | (tick_codes != 0))
        kept = idx[keep]
        if len(kept) == 0:
            continue
        t0 = firsts[p + 1][kept] / plan.rates[p]
        for j, (f, length) in enumerate(zip(plan.rates, plan.lengths, strict=True)):
            Xs[j].append(_gather(resampled[f], firsts[j + 1][kept], length, pad))
            offsets[j] += (firsts[j + 1][kept] / f - t0).sum()
        codes.append(tick_codes[keep] - 1)
        purity.append(tick_purity[keep])
        for name, classes in dataset.tasks.items():
            task_tick_codes, task_tick_purity = _label_ticks(
                s.tasks[name], anchor[kept], firsts[0][kept], plan.label_len, len(classes), label, pad
            )
            task_codes[name].append(task_tick_codes - 1)
            task_purity[name].append(task_tick_purity)
        subj.append(np.full(len(kept), s.subject, dtype=object))
        sess.append(np.full(len(kept), i, dtype=np.int32))
        start.append(t0)

    n = sum(len(c) for c in codes)
    if n == 0:
        raise ValueError(f"No tick of {dataset.name} has complete, labelled windows at scales {plan.names}")
    logger.debug("{}: {} ticks every {}s, windows {} ({}-aligned)", dataset.name, n, every, plan.names, align)
    stacked = [np.ascontiguousarray(np.concatenate(x, axis=0), dtype=np.float32) for x in Xs]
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
