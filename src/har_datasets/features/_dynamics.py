"""Helpers shared by the nonlinear extractors: standardising, delay embedding, run lengths and batch sizes."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from har_datasets.core.types import FloatArray, IntArray

_EPS = 1e-12

#: the most memory a batch of pairwise (n_timesteps x n_timesteps) comparisons may take, as float64
PAIRWISE_BYTES = 16 * 2**20


def standardised(X: FloatArray) -> FloatArray:
    """Each series (along the last axis) less its mean and over its standard deviation; a constant series is zeros."""
    centred = X - X.mean(axis=-1, keepdims=True)
    sd = centred.std(axis=-1, keepdims=True)
    ok = sd > _EPS
    out: FloatArray = np.where(ok, centred / np.where(ok, sd, 1.0), 0.0)
    return out


def embed(X: FloatArray, dimension: int, delay: int = 1) -> FloatArray:
    """Delay embedding along the last axis: ``(..., T)`` to ``(..., T - (dimension - 1) * delay, dimension)`` (view)."""
    span = (dimension - 1) * delay + 1
    if X.shape[-1] < span:
        raise ValueError(f"Windows of {X.shape[-1]} samples are too short to embed {dimension} samples {delay} apart")
    out: FloatArray = sliding_window_view(X, span, axis=-1)[..., ::delay]
    return out


def runs(mask: np.ndarray) -> tuple[IntArray, IntArray, IntArray]:
    """The runs of ``True`` along the last axis of ``mask``.

    Returns:
        ``(row, start, length)`` of every run, in order: ``row`` is the flat index of the run's row (over every axis but
        the last).

    Example:
        >>> [a.tolist() for a in runs(np.array([[True, True, False, True], [False, True, True, True]]))]
        [[0, 0, 1], [0, 3, 1], [2, 1, 3]]
    """
    rows = mask.reshape(-1, mask.shape[-1])
    n = rows.shape[1]
    padded = np.zeros((rows.shape[0], n + 2), dtype=bool)
    padded[:, 1:-1] = rows
    starts = np.flatnonzero(padded[:, 1:] & ~padded[:, :-1])  # flat positions in the (rows, n + 1) steps
    ends = np.flatnonzero(~padded[:, 1:] & padded[:, :-1])
    row, start = np.divmod(starts, n + 1)
    return row, start, ends - starts


def distribution(codes: np.ndarray, n_patterns: int) -> FloatArray:
    """Shares of the integer codes ``0..n_patterns - 1`` along the last axis of ``codes``: ``(..., n_patterns)``."""
    lead, length = codes.shape[:-1], codes.shape[-1]
    offset = (np.arange(int(np.prod(lead)), dtype=np.intp) * n_patterns).reshape(*lead, 1)
    counts = np.bincount((codes + offset).ravel(), minlength=int(np.prod(lead)) * n_patterns)
    out: FloatArray = counts.reshape(*lead, n_patterns) / length
    return out


def pairwise_batch(n_channels: int, n_timesteps: int) -> int:
    """Windows per batch for an extractor comparing every pair of samples (or templates) of a window."""
    return max(1, PAIRWISE_BYTES // max(1, n_channels * n_timesteps**2 * 8))


def log_slope(x: FloatArray, y: FloatArray) -> FloatArray:
    """Least-squares slope of ``log(y)`` on ``log(x)``, along the last axis of ``y`` (zeros in ``y`` count as tiny)."""
    lx = np.log(x) - np.log(x).mean()
    ly = np.log(np.maximum(y, _EPS))
    out: FloatArray = ((ly - ly.mean(axis=-1, keepdims=True)) * lx).sum(axis=-1) / (lx**2).sum()
    return out
