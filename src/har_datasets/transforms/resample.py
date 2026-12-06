"""Sampling-rate conversion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from har_datasets.core.dataset import HARDataset
from har_datasets.core.types import IntArray
from har_datasets.logging import logger
from har_datasets.transforms._select import require_finite


def _ratio(fs_in: float, fs_out: float, max_denominator: int) -> tuple[int, int]:
    """``(up, down)``: the rate change as a fraction of small integers."""
    ratio = (Fraction(str(fs_out)) / Fraction(str(fs_in))).limit_denominator(max_denominator)
    if ratio.numerator == 0:
        raise ValueError(
            f"Cannot resample from {fs_in:g} Hz to {fs_out:g} Hz: the ratio is below 1/{max_denominator} "
            "(raise max_denominator or choose a higher rate)"
        )
    return ratio.numerator, ratio.denominator


def resampled_length(n: int, fs_in: float, fs_out: float, *, max_denominator: int = 1000) -> int:
    """The number of samples :func:`resample_session` makes of ``n`` samples (without resampling them).

    Example:
        >>> resampled_length(100, 50, 20), resampled_length(101, 50, 20), resampled_length(7, 50, 50)
        (40, 41, 7)
    """
    if fs_out == fs_in:
        return n
    up, down = _ratio(fs_in, fs_out, max_denominator)
    return -(-n * up // down)


def resample_session(
    data: np.ndarray, fs_in: float, fs_out: float, binary: Sequence[int] = (), *, max_denominator: int = 1000
) -> tuple[np.ndarray, IntArray]:
    """One session's samples at ``fs_out`` Hz, and the original sample nearest to each new one.

    Signals are low-pass filtered and resampled by a polyphase filter (``padtype="line"`` limits edge effects). The
    ``binary`` columns (0/1 states, see :data:`~har_datasets.core.vocabulary.ModalityKind`) take the nearest original
    sample instead, so they stay 0 or 1. Index labels with the returned positions to resample them the same way.

    Args:
        data: ``(n_samples, n_channels)`` samples at ``fs_in`` Hz.
        fs_in: Sampling rate of ``data``.
        fs_out: Sampling rate wanted.
        binary: Column indices of binary channels.
        max_denominator: Largest denominator of the rate ratio ``fs_out / fs_in``.

    Returns:
        ``(resampled, nearest)``: the samples at ``fs_out`` (float32; ``data`` itself when the rates are equal) and,
        for each, the index of the nearest original sample.

    Example:
        >>> import numpy as np
        >>> x = np.column_stack([np.sin(np.arange(100) / 5), np.arange(100) // 10 % 2]).astype(np.float32)
        >>> out, nearest = resample_session(x, 50, 20, binary=[1])
        >>> out.shape, sorted(set(out[:, 1].tolist())), nearest[:4].tolist()
        ((40, 2), [0.0, 1.0], [0, 2, 5, 8])
    """
    if fs_out == fs_in:
        return data, np.arange(len(data))
    up, down = _ratio(fs_in, fs_out, max_denominator)
    if len(data) < 2:  # too short to filter: the nearest sample is all there is
        n_out = -(-len(data) * up // down)
        nearest = np.zeros(n_out, dtype=np.int64)
        return np.asarray(data[nearest], dtype=np.float32), nearest
    out = resample_poly(data.astype(np.float64), up, down, axis=0, padtype="line").astype(np.float32)
    nearest = np.minimum(np.round(np.arange(out.shape[0]) * down / up).astype(np.int64), len(data) - 1)
    if len(binary):
        out[:, binary] = data[:, binary][nearest]
    return out, nearest


def resample(ds: HARDataset, fs: float, max_denominator: int = 1000) -> HARDataset:
    """Resample every session to ``fs`` Hz (see :func:`resample_session`).

    Signals use polyphase filtering (anti-aliased); labels and binary channels (0/1 states, see
    :data:`~har_datasets.core.vocabulary.ModalityKind`) take the nearest original sample, so they keep their values.
    Sessions shorter than two samples are dropped.

    Raises:
        ValueError: If a signal has non-finite values (the filter would spread them): fill them first with
            :func:`~har_datasets.transforms.interpolate_missing`.
    """
    if fs == ds.fs:
        return ds
    up, down = _ratio(ds.fs, fs, max_denominator)
    logger.debug("{}: resampling {:g} Hz -> {:g} Hz (up={}, down={})", ds.name, ds.fs, fs, up, down)
    binary = [i for i, c in enumerate(ds.channels) if c.kind == "binary"]
    require_finite(ds, [i for i in range(len(ds.channels)) if i not in binary], "resample")
    sessions = []
    for s in ds.sessions:
        if len(s) < 2:
            continue
        data, idx = resample_session(s.data, ds.fs, fs, binary, max_denominator=max_denominator)
        tasks = {k: v[idx] for k, v in s.tasks.items()}  # every task's labels, like the target's
        sessions.append(replace(s, data=data, labels=s.labels[idx], tasks=tasks))
    return replace(ds, fs=float(fs), sessions=tuple(sessions))
