"""Poincaré (return) plots: each sample against the one a lag later, as in heart-rate variability.

Heart-rate analysis plots each beat-to-beat interval against the next and summarises the cloud of points:

* ``sd1``: its spread across the identity line, the standard deviation of ``(x[t + lag] - x[t]) / sqrt(2)``
  (short-term variability);
* ``sd2``: its spread along the line, the standard deviation of ``(x[t + lag] + x[t]) / sqrt(2)`` (long-term
  variability);
* ``sd_ratio``: ``sd1 / sd2``, near 1 for white noise and near 0 for a signal that changes slowly over the lag;
* ``guzik_index`` (Guzik et al., 2006): the share of the points' squared distances from the line held by the points
  above it (rises: ``x[t + lag] > x[t]``). Squared, because the plain distances of the rises and falls of a window
  differ only by its last value less its first;
* ``porta_index`` (Porta et al., 2008): the share of the points off the line that lie below it (falls).

The last two are 0.5 for a time-reversible signal (one that looks the same played backwards); a signal that rises
slowly and falls fast, or the reverse, moves them away from 0.5. Here the plot is drawn at several lags in seconds, so
the same summaries describe any signal: at short lags they describe its smoothness, at longer ones its rhythm.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

_EPS = 1e-12

#: the statistics :class:`PoincareFeatures` gives at each lag, in order
POINCARE_STATISTICS: tuple[str, ...] = ("sd1", "sd2", "sd_ratio", "guzik_index", "porta_index")


def poincare(X: FloatArray, lag: int) -> FloatArray:
    """The Poincaré statistics (:data:`POINCARE_STATISTICS`) of the series along the last axis at ``lag`` samples.

    Returns:
        ``(..., 5)``. With no point off the identity line (a constant series) both indices are 0.5.

    Example:
        >>> x = np.random.default_rng(0).standard_normal(20000)
        >>> np.round(poincare(x, 1), 1).tolist()  # white noise: a round cloud, symmetric about the line
        [1.0, 1.0, 1.0, 0.5, 0.5]
    """
    before, after = X[..., :-lag], X[..., lag:]
    rise = after - before
    sd1 = rise.std(axis=-1) / math.sqrt(2)
    sd2 = (after + before).std(axis=-1) / math.sqrt(2)
    squared = rise**2
    off = squared.sum(axis=-1)
    guzik = np.where(off > _EPS, np.where(rise > 0, squared, 0.0).sum(axis=-1) / np.where(off > _EPS, off, 1.0), 0.5)
    moved = (rise != 0).sum(axis=-1)
    porta = np.where(moved > 0, (rise < 0).sum(axis=-1) / np.maximum(moved, 1), 0.5)
    ratio = np.where(sd2 > _EPS, sd1 / np.where(sd2 > _EPS, sd2, 1.0), 0.0)
    return np.stack([sd1, sd2, ratio, guzik, porta], axis=-1)


class PoincareFeatures(PerChannelFeatures):
    """Per-channel Poincaré plot statistics (SD1, SD2, their ratio, Guzik's and Porta's indices) at several lags.

    Args:
        fs: Sampling rate of the windows in Hz (required): lags in seconds are converted to samples with it.
        lags: Lags in seconds (each at least one sample, at most the window less one).
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> x = np.random.default_rng(0).standard_normal((4, 3, 128))
        >>> f = PoincareFeatures(fs=50, lags=[0.02, 0.1]).fit(x)
        >>> f.transform(x).shape, str(f.get_feature_names_out()[1])
        ((4, 30), 'ch0__sd2_0.02s')
    """

    def __init__(
        self, *, fs: float, lags: Sequence[float] = (0.02, 0.1, 0.25), channel_names: Sequence[str] | None = None
    ) -> None:
        self.fs = fs
        self.lags = lags
        self.channel_names = channel_names

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape and check the lags.

        Raises:
            ValueError: If no lag is given, or a lag is negative.
        """
        super().fit(X, y)
        if not len(self.lags) or min(self.lags) < 0:
            raise ValueError(f"PoincareFeatures needs lags of zero seconds or more, got {self.lags}")
        if self.n_timesteps_ < 2:
            raise ValueError("PoincareFeatures needs windows of at least two samples")
        return self

    def _lag_samples(self) -> list[int]:
        return [min(max(1, round(lag * self.fs)), self.n_timesteps_ - 1) for lag in self.lags]

    def _per_channel(self, X: FloatArray) -> FloatArray:
        return np.concatenate([poincare(X, lag) for lag in self._lag_samples()], axis=2)

    def _statistic_names(self) -> list[str]:
        return [f"{name}_{lag:g}s" for lag in self.lags for name in POINCARE_STATISTICS]
