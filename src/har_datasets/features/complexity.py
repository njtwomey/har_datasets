"""Signal complexity: Hjorth parameters, permutation entropy and fractal dimensions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

_EPS = 1e-12


def hjorth(X: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Hjorth activity, mobility and complexity along the last axis."""
    dx = np.diff(X, axis=-1)
    ddx = np.diff(dx, axis=-1)
    v0, v1, v2 = X.var(axis=-1), dx.var(axis=-1), ddx.var(axis=-1)
    mobility = np.sqrt(v1 / np.maximum(v0, _EPS))
    complexity = np.sqrt(v2 / np.maximum(v1, _EPS)) / np.maximum(mobility, _EPS)
    return v0, mobility, np.where(v1 > _EPS, complexity, 0.0)


def ordinal_distribution(X: FloatArray, order: int = 3, delay: int = 1) -> FloatArray:
    """How often each ordinal pattern of ``order`` samples, ``delay`` apart, occurs along the last axis (Bandt & Pompe).

    Args:
        X: Input ``(..., T)``.
        order: Embedding dimension.
        delay: Embedding delay in samples.

    Returns:
        Shares ``(..., order!)`` summing to one, patterns in the order of their Lehmer codes.
    """
    emb = sliding_window_view(X, (order - 1) * delay + 1, axis=-1)[..., ::delay]
    # each pattern by its Lehmer code: how many later samples are below each sample, in the factorial number system;
    # ties go to the earlier sample, as a stable sort orders them
    codes = np.zeros(emb.shape[:-1], dtype=np.intp)
    for i in range(order - 1):
        below = (emb[..., i + 1 :] < emb[..., i : i + 1]).sum(axis=-1)
        codes += below * math.factorial(order - 1 - i)
    n_patterns = math.factorial(order)
    lead, length = codes.shape[:-1], codes.shape[-1]
    codes += (np.arange(int(np.prod(lead))) * n_patterns).reshape(*lead, 1)  # one run of codes per series
    counts = np.bincount(codes.ravel(), minlength=codes.size // length * n_patterns).reshape(*lead, n_patterns)
    p: FloatArray = counts / length
    return p


def permutation_entropy(X: FloatArray, order: int = 3, delay: int = 1) -> FloatArray:
    """Normalised permutation entropy (Bandt & Pompe, 2002) along the last axis.

    Args:
        X: Input ``(..., T)``.
        order: Embedding dimension.
        delay: Embedding delay in samples.

    Returns:
        Entropy in ``[0, 1]``.
    """
    p = ordinal_distribution(X, order, delay)
    out: FloatArray = shannon(p) / np.log(p.shape[-1])
    return out


def shannon(p: FloatArray) -> FloatArray:
    """Shannon entropy (nats) of distributions along the last axis."""
    out: FloatArray = -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=-1)
    return out


def katz_fd(X: FloatArray) -> FloatArray:
    """Katz fractal dimension along the last axis."""
    n = X.shape[-1] - 1
    length = np.abs(np.diff(X, axis=-1)).sum(axis=-1)
    extent = np.abs(X - X[..., :1]).max(axis=-1)
    ok = (length > _EPS) & (extent > _EPS)
    out: FloatArray = np.where(
        ok, np.log10(n) / (np.log10(n) + np.log10(np.where(ok, extent / np.maximum(length, _EPS), 1.0))), 1.0
    )
    return out


def petrosian_fd(X: FloatArray) -> FloatArray:
    """Petrosian fractal dimension along the last axis."""
    n = X.shape[-1]
    d = np.diff(X, axis=-1)
    changes = (np.signbit(d[..., 1:]) != np.signbit(d[..., :-1])).sum(axis=-1)
    out: FloatArray = np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * changes)))
    return out


def higuchi_fd(X: FloatArray, kmax: int = 8) -> FloatArray:
    """Higuchi fractal dimension along the last axis (vectorised over leading axes)."""
    n = X.shape[-1]
    ks = np.arange(1, kmax + 1)
    log_l = []
    for k in ks:
        lagged = np.abs(X[..., k:] - X[..., :-k])  # every lag-k difference; start m uses lagged[m::k]
        lengths = []
        for m in range(k):
            steps = len(range(m, n - k, k))
            if steps < 1:
                continue
            lengths.append(lagged[..., m::k].sum(axis=-1) * (n - 1) / (steps * k) / k)
        log_l.append(np.log(np.maximum(np.mean(lengths, axis=0), _EPS)))
    y = np.stack(log_l, axis=-1)
    x = np.log(1.0 / ks)
    x = x - x.mean()
    out: FloatArray = ((y - y.mean(axis=-1, keepdims=True)) * x).sum(axis=-1) / (x**2).sum()
    return out


#: name -> function of the windows returning ``(n_windows, n_channels)``
COMPLEXITY_FEATURES: dict[str, Callable[[FloatArray], FloatArray]] = {
    "hjorth_activity": lambda X: hjorth(X)[0],
    "hjorth_mobility": lambda X: hjorth(X)[1],
    "hjorth_complexity": lambda X: hjorth(X)[2],
    "permutation_entropy": permutation_entropy,
    "katz_fd": katz_fd,
    "petrosian_fd": petrosian_fd,
    "higuchi_fd": higuchi_fd,
}


#: the Hjorth parameters: which of :func:`hjorth`'s results each is
_HJORTH = {"hjorth_activity": 0, "hjorth_mobility": 1, "hjorth_complexity": 2}


class ComplexityFeatures(PerChannelFeatures):
    """Per-channel complexity measures.

    Args:
        features: Names from :data:`COMPLEXITY_FEATURES`; all by default.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(self, features: Sequence[str] | None = None, channel_names: Sequence[str] | None = None) -> None:
        self.features = features
        self.channel_names = channel_names

    def _selected(self) -> list[str]:
        names = list(self.features) if self.features is not None else list(COMPLEXITY_FEATURES)
        unknown = sorted(set(names) - set(COMPLEXITY_FEATURES))
        if unknown:
            raise ValueError(f"Unknown complexity features {unknown}; available: {sorted(COMPLEXITY_FEATURES)}")
        return names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        selected = self._selected()
        parameters = hjorth(X) if set(selected) & set(_HJORTH) else None  # all three at once
        columns = [
            parameters[_HJORTH[n]] if parameters is not None and n in _HJORTH else COMPLEXITY_FEATURES[n](X)
            for n in selected
        ]
        return np.stack(columns, axis=2)

    def _statistic_names(self) -> list[str]:
        return self._selected()
