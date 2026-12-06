"""Distributional summary statistics: moments, order statistics and histogram entropy.

These ignore sample order; see :mod:`~har_datasets.features.temporal` for order-dependent features.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property

import numpy as np

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

_EPS = 1e-8


class _Moments:
    """Lazily computed, shared intermediate results for one batch of windows."""

    def __init__(self, X: FloatArray) -> None:
        self.X = X

    @cached_property
    def sorted(self) -> FloatArray:
        return np.sort(self.X, axis=2)

    @cached_property
    def mean(self) -> FloatArray:
        return self.X.mean(axis=2)

    @cached_property
    def std(self) -> FloatArray:
        return self.X.std(axis=2)

    @cached_property
    def centred(self) -> FloatArray:
        return self.X - self.mean[..., None]

    @cached_property
    def z(self) -> FloatArray:
        scale = np.where(self.std > _EPS, self.std, 1.0)
        return self.centred / scale[..., None]

    @cached_property
    def z2(self) -> FloatArray:
        return self.z * self.z

    def quantile(self, p: float) -> FloatArray:
        """Linear-interpolated quantile computed from the cached sorted windows."""
        pos = p * (self.X.shape[2] - 1)
        lo, hi = int(np.floor(pos)), int(np.ceil(pos))
        frac = pos - lo
        out: FloatArray = self.sorted[..., lo] * (1 - frac) + self.sorted[..., hi] * frac
        return out

    def standardised_moment(self, k: int) -> FloatArray:
        """Mean of ``z**k``; the third and fourth from the shared ``z²`` (products, not powers: cheaper)."""
        zk = self.z2 * self.z if k == 3 else self.z2 * self.z2 if k == 4 else self.z**k
        out: FloatArray = np.where(self.std > _EPS, zk.mean(axis=2), 0.0)
        return out


def _histogram_entropy(m: _Moments, bins: int = 16) -> FloatArray:
    """Normalised Shannon entropy of a fixed-bin histogram spanning each window's range."""
    lo, hi = m.sorted[..., :1], m.sorted[..., -1:]
    width = np.where(hi - lo > _EPS, hi - lo, 1.0)
    idx = np.clip(((m.X - lo) / width * bins).astype(np.intp), 0, bins - 1)
    n, c, t = idx.shape
    idx += (np.arange(n * c) * bins).reshape(n, c, 1)  # one run of bins per window and channel: a single bincount
    counts = np.bincount(idx.ravel(), minlength=n * c * bins).reshape(n, c, bins) / t
    ent = -(counts * np.log(np.where(counts > 0, counts, 1.0))).sum(axis=2) / np.log(bins)
    return np.where((hi - lo)[..., 0] > _EPS, ent, 0.0)


#: name -> function of the shared moments returning ``(n_windows, n_channels)``
STATISTICS: dict[str, Callable[[_Moments], FloatArray]] = {
    "mean": lambda m: m.mean,
    "std": lambda m: m.std,
    "var": lambda m: m.std**2,
    "cv": lambda m: np.where(np.abs(m.mean) > _EPS, m.std / np.where(np.abs(m.mean) > _EPS, np.abs(m.mean), 1.0), 0.0),
    "min": lambda m: m.sorted[..., 0],
    "max": lambda m: m.sorted[..., -1],
    "range": lambda m: m.sorted[..., -1] - m.sorted[..., 0],
    "median": lambda m: m.quantile(0.5),
    "q05": lambda m: m.quantile(0.05),
    "q10": lambda m: m.quantile(0.1),
    "q25": lambda m: m.quantile(0.25),
    "q75": lambda m: m.quantile(0.75),
    "q90": lambda m: m.quantile(0.9),
    "q95": lambda m: m.quantile(0.95),
    "iqr": lambda m: m.quantile(0.75) - m.quantile(0.25),
    "mad": lambda m: np.median(np.abs(m.X - m.quantile(0.5)[..., None]), axis=2),
    "rms": lambda m: np.sqrt((m.X**2).mean(axis=2)),
    "skew": lambda m: m.standardised_moment(3),
    "kurtosis": lambda m: m.standardised_moment(4) - 3.0,
    "histogram_entropy": _histogram_entropy,
}


class StatisticalFeatures(PerChannelFeatures):
    """Per-channel distributional statistics (moments, quantiles, dispersion, histogram entropy).

    Args:
        statistics: Names from :data:`STATISTICS` to compute; all of them by default.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> import numpy as np
        >>> StatisticalFeatures(statistics=["mean", "std"]).fit_transform(np.ones((4, 3, 50))).shape
        (4, 6)
    """

    def __init__(self, statistics: Sequence[str] | None = None, channel_names: Sequence[str] | None = None) -> None:
        self.statistics = statistics
        self.channel_names = channel_names

    def _selected(self) -> list[str]:
        names = list(self.statistics) if self.statistics is not None else list(STATISTICS)
        unknown = sorted(set(names) - set(STATISTICS))
        if unknown:
            raise ValueError(f"Unknown statistics {unknown}; available: {sorted(STATISTICS)}")
        return names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        m = _Moments(X)
        return np.stack([STATISTICS[name](m) for name in self._selected()], axis=2)

    def _statistic_names(self) -> list[str]:
        return self._selected()
