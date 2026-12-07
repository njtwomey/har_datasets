"""Waveform shape: the dimensionless factors of vibration analysis, L-moments and the Teager-Kaiser energy.

* From machine-condition monitoring (on the window less its mean, so a sensor's offset, such as gravity, does not
  count): ``crest_factor`` (peak over RMS), ``impulse_factor`` (peak over mean absolute value), ``shape_factor`` (RMS
  over mean absolute value) and ``clearance_factor`` (peak over the squared mean square root of the absolute value).
  All are large for impulsive signals (impacts, footfalls) and small for smooth, sine-like ones.
* L-moments (Hosking, 1990), from hydrology: ``l_scale`` (half the mean absolute difference of two samples),
  ``l_skewness`` and ``l_kurtosis`` (third and fourth L-moments over the second). Like the standard deviation,
  skewness and kurtosis, but robust to outliers and defined for any distribution.
* The Teager-Kaiser energy operator (Kaiser, 1990), from speech and EMG: ``x[t] ** 2 - x[t - 1] * x[t + 1]`` of the
  centred window, times ``fs ** 2``; for a sine of amplitude ``A`` and angular frequency ``w`` it is near
  ``(A * w) ** 2``, energy that grows with both amplitude and frequency. ``teager_mean`` and ``teager_std`` summarise
  it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

_EPS = 1e-12


def _ratio(a: FloatArray, b: FloatArray) -> FloatArray:
    out: FloatArray = np.where(b > _EPS, a / np.where(b > _EPS, b, 1.0), 0.0)
    return out


def l_moments(X: FloatArray) -> FloatArray:
    """The first four sample L-moments along the last axis (Hosking, 1990): ``(..., 4)``.

    Example:
        >>> lam = l_moments(np.random.default_rng(0).standard_normal(100000))
        >>> round(float(lam[1]), 2), round(float(lam[3] / lam[1]), 3)  # a normal's: 1 / sqrt(pi) and 0.1226
        (0.56, 0.123)
    """
    n = X.shape[-1]
    x = np.sort(X, axis=-1)
    i = np.arange(n, dtype=np.float64)
    b0 = x.mean(axis=-1)
    b1 = (x * i).sum(axis=-1) / (n * (n - 1))
    b2 = (x * i * (i - 1)).sum(axis=-1) / (n * (n - 1) * (n - 2))
    b3 = (x * i * (i - 1) * (i - 2)).sum(axis=-1) / (n * (n - 1) * (n - 2) * (n - 3))
    return np.stack([b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0, 20 * b3 - 30 * b2 + 12 * b1 - b0], axis=-1)


def teager_kaiser(X: FloatArray) -> FloatArray:
    """The Teager-Kaiser energy ``x[t] ** 2 - x[t - 1] * x[t + 1]`` along the last axis (two samples shorter)."""
    out: FloatArray = X[..., 1:-1] ** 2 - X[..., :-2] * X[..., 2:]
    return out


class _Shape:
    """What the waveform features share, computed once."""

    def __init__(self, X: FloatArray, fs: float) -> None:
        self.centred = X - X.mean(axis=-1, keepdims=True)
        self.fs = fs
        magnitude = np.abs(self.centred)
        self.peak = magnitude.max(axis=-1)
        self.mean_abs = magnitude.mean(axis=-1)
        self.rms = np.sqrt((self.centred**2).mean(axis=-1))
        self.root = np.sqrt(magnitude).mean(axis=-1) ** 2
        self._l: FloatArray | None = None
        self._teager: FloatArray | None = None

    @property
    def l(self) -> FloatArray:  # noqa: E743 - the usual name of L-moments
        if self._l is None:
            self._l = l_moments(self.centred)
        return self._l

    @property
    def teager(self) -> FloatArray:
        if self._teager is None:
            self._teager = teager_kaiser(self.centred) * self.fs**2
        return self._teager


#: name -> function of the shared computations returning ``(n_windows, n_channels)``
WAVEFORM_FEATURES: dict[str, Callable[[_Shape], FloatArray]] = {
    "crest_factor": lambda s: _ratio(s.peak, s.rms),
    "impulse_factor": lambda s: _ratio(s.peak, s.mean_abs),
    "shape_factor": lambda s: _ratio(s.rms, s.mean_abs),
    "clearance_factor": lambda s: _ratio(s.peak, s.root),
    "l_scale": lambda s: s.l[..., 1],
    "l_skewness": lambda s: _ratio(s.l[..., 2], s.l[..., 1]),
    "l_kurtosis": lambda s: _ratio(s.l[..., 3], s.l[..., 1]),
    "teager_mean": lambda s: s.teager.mean(axis=-1),
    "teager_std": lambda s: s.teager.std(axis=-1),
}


class WaveformFeatures(PerChannelFeatures):
    """Per-channel waveform shape: crest, impulse, shape and clearance factors, L-moments and Teager-Kaiser energy.

    Args:
        fs: Sampling rate of the windows in Hz (required): the Teager-Kaiser energy is per second squared.
        features: Names from :data:`WAVEFORM_FEATURES`; all by default.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> t = np.arange(100) / 50
        >>> x = np.stack([np.sin(2 * np.pi * t), (t % 1 < 0.04) * 1.0])[:, None]  # a sine and a click a second
        >>> np.round(WaveformFeatures(fs=50, features=["crest_factor"]).fit_transform(x), 1).tolist()
        [[1.4], [4.9]]
    """

    def __init__(
        self, *, fs: float, features: Sequence[str] | None = None, channel_names: Sequence[str] | None = None
    ) -> None:
        self.fs = fs
        self.features = features
        self.channel_names = channel_names

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape and check the windows have the four samples L-moments need.

        Raises:
            ValueError: If the windows are shorter than four samples, or a feature name is unknown.
        """
        super().fit(X, y)
        self._selected()
        if self.n_timesteps_ < 4:
            raise ValueError("WaveformFeatures needs windows of at least four samples")
        return self

    def _selected(self) -> list[str]:
        names = list(self.features) if self.features is not None else list(WAVEFORM_FEATURES)
        unknown = sorted(set(names) - set(WAVEFORM_FEATURES))
        if unknown:
            raise ValueError(f"Unknown waveform features {unknown}; available: {list(WAVEFORM_FEATURES)}")
        return names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        shared = _Shape(X, self.fs)
        return np.stack([WAVEFORM_FEATURES[n](shared) for n in self._selected()], axis=2)

    def _statistic_names(self) -> list[str]:
        return self._selected()
