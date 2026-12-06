"""Order-dependent time-domain features: crossings, slope changes, waveform length, runs and positions."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures


def _crossing_rate(x: FloatArray) -> FloatArray:
    s = np.signbit(x)
    out: FloatArray = (s[..., 1:] != s[..., :-1]).mean(axis=-1)
    return out


def longest_run(mask: np.ndarray) -> FloatArray:
    """Length of the longest run of ``True`` along the last axis, as a fraction of its length.

    Args:
        mask: Boolean array ``(..., T)``.

    Returns:
        Array ``(...)`` with values in ``[0, 1]``.
    """
    c = np.cumsum(mask, axis=-1)
    last_false = np.maximum.accumulate(np.where(mask, 0, c), axis=-1)
    out: FloatArray = (c - last_false).max(axis=-1) / mask.shape[-1]
    return out


#: name -> f(X, fs) returning ``(n_windows, n_channels)``
TEMPORAL_FEATURES: dict[str, Callable[[FloatArray, float], FloatArray]] = {
    "zero_crossing_rate": lambda X, fs: _crossing_rate(X) * fs,
    "mean_crossing_rate": lambda X, fs: _crossing_rate(X - X.mean(axis=2, keepdims=True)) * fs,
    "slope_sign_change_rate": lambda X, fs: _crossing_rate(np.diff(X, axis=2)) * fs,
    "waveform_length": lambda X, fs: np.abs(np.diff(X, axis=2)).sum(axis=2) / (X.shape[2] / fs),
    "mean_abs_diff": lambda X, fs: np.abs(np.diff(X, axis=2)).mean(axis=2) * fs,
    "max_abs_diff": lambda X, fs: np.abs(np.diff(X, axis=2)).max(axis=2) * fs,
    "mean_abs_second_diff": lambda X, fs: np.abs(np.diff(X, n=2, axis=2)).mean(axis=2) * fs**2,
    "longest_above_mean": lambda X, fs: longest_run(X.mean(axis=2, keepdims=True) < X),
    "longest_below_mean": lambda X, fs: longest_run(X.mean(axis=2, keepdims=True) > X),
    "argmax_position": lambda X, fs: X.argmax(axis=2) / X.shape[2],
    "argmin_position": lambda X, fs: X.argmin(axis=2) / X.shape[2],
    "trend_slope": lambda X, fs: _slope(X) * fs,
}


def _slope(X: FloatArray) -> FloatArray:
    """Least-squares linear trend per sample."""
    t = np.arange(X.shape[2]) - (X.shape[2] - 1) / 2
    out: FloatArray = (X * t).sum(axis=2) / (t**2).sum()
    return out


class TemporalFeatures(PerChannelFeatures):
    """Per-channel order-dependent features; rates are per second and slopes per second.

    Args:
        fs: Sampling rate of the windows in Hz (required; feature specs and evaluations pass the windows' rate).
            ``fs=1`` gives per-sample units.
        features: Names from :data:`TEMPORAL_FEATURES`; all by default.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> import numpy as np
        >>> x = np.sin(np.linspace(0, 4 * np.pi, 100))[None, None, :]
        >>> TemporalFeatures(fs=100, features=["zero_crossing_rate"]).fit_transform(x).round(1)
        array([[3.]])
    """

    def __init__(
        self, *, fs: float, features: Sequence[str] | None = None, channel_names: Sequence[str] | None = None
    ) -> None:
        self.fs = fs
        self.features = features
        self.channel_names = channel_names

    def _selected(self) -> list[str]:
        names = list(self.features) if self.features is not None else list(TEMPORAL_FEATURES)
        unknown = sorted(set(names) - set(TEMPORAL_FEATURES))
        if unknown:
            raise ValueError(f"Unknown temporal features {unknown}; available: {sorted(TEMPORAL_FEATURES)}")
        return names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        return np.stack([TEMPORAL_FEATURES[n](X, self.fs) for n in self._selected()], axis=2)

    def _statistic_names(self) -> list[str]:
        return self._selected()
