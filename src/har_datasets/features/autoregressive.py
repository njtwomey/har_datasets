"""Autoregressive model coefficients and autocorrelation features."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

_EPS = 1e-12


def burg(x: FloatArray, order: int) -> tuple[FloatArray, FloatArray]:
    """Batched Burg estimate of AR coefficients.

    The model is ``x[t] + a[0] x[t-1] + ... + a[p-1] x[t-p] = e[t]``.

    Args:
        x: Series shaped ``(n_series, n_timesteps)``; each series is mean-centred internally.
        order: Model order ``p``.

    Returns:
        ``(a, k)``: AR coefficients and reflection coefficients, both shaped ``(n_series, order)``.
    """
    x = x - x.mean(axis=1, keepdims=True)
    n = x.shape[0]
    f, b = x[:, 1:].copy(), x[:, :-1].copy()
    a = np.zeros((n, 0))
    ks = []
    for _ in range(order):
        den = (f * f).sum(axis=1) + (b * b).sum(axis=1)
        k = np.where(den > _EPS, -2.0 * (f * b).sum(axis=1) / np.where(den > _EPS, den, 1.0), 0.0)
        a = np.concatenate([a, np.zeros((n, 1))], axis=1) + k[:, None] * np.concatenate(
            [a[:, ::-1], np.ones((n, 1))], axis=1
        )
        f, b = (f + k[:, None] * b)[:, 1:], (b + k[:, None] * f)[:, :-1]
        ks.append(k)
    return a, np.stack(ks, axis=1) if ks else np.zeros((n, 0))


def autocorrelation(x: FloatArray, max_lag: int) -> FloatArray:
    """Biased, normalised autocorrelation for lags ``0..max_lag`` (FFT-based).

    Args:
        x: Series shaped ``(n_series, n_timesteps)``.
        max_lag: Largest lag returned.

    Returns:
        Array shaped ``(n_series, max_lag + 1)`` with lag 0 equal to 1 (0 for constant series).
    """
    x = x - x.mean(axis=1, keepdims=True)
    n = x.shape[1]
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, nfft, axis=1)
    acov = np.fft.irfft(spec * np.conj(spec), nfft, axis=1)[:, : max_lag + 1]
    var = acov[:, :1]
    return np.where(var > _EPS, acov / np.where(var > _EPS, var, 1.0), 0.0)


def yule_walker(x: FloatArray, order: int) -> tuple[FloatArray, FloatArray]:
    """Batched Yule-Walker AR estimate via the Levinson-Durbin recursion.

    Args:
        x: Series shaped ``(n_series, n_timesteps)``.
        order: Model order ``p``.

    Returns:
        ``(a, k)`` as for :func:`burg`.
    """
    r = autocorrelation(x, order)
    n = x.shape[0]
    a = np.zeros((n, 0))
    err = r[:, 0].copy()
    ks = []
    for m in range(1, order + 1):
        acc = r[:, m] + (a * r[:, m - 1 : 0 : -1]).sum(axis=1)
        k = np.where(err > _EPS, -acc / np.where(err > _EPS, err, 1.0), 0.0)
        a = np.concatenate([a, np.zeros((n, 1))], axis=1) + k[:, None] * np.concatenate(
            [a[:, ::-1], np.ones((n, 1))], axis=1
        )
        err = err * (1 - k**2)
        ks.append(k)
    return a, np.stack(ks, axis=1) if ks else np.zeros((n, 0))


class AutoregressiveFeatures(PerChannelFeatures):
    """Per-channel AR model coefficients (and optionally reflection coefficients).

    Args:
        order: AR model order.
        method: ``"burg"`` (better for short windows) or ``"yule_walker"``.
        reflection: Also return the reflection (partial autocorrelation) coefficients.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        order: int = 4,
        method: Literal["burg", "yule_walker"] = "burg",
        reflection: bool = False,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.order = order
        self.method = method
        self.reflection = reflection
        self.channel_names = channel_names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        n, c, t = X.shape
        fn = burg if self.method == "burg" else yule_walker
        a, k = fn(X.reshape(n * c, t), self.order)
        out = np.concatenate([a, k], axis=1) if self.reflection else a
        return out.reshape(n, c, -1)

    def _statistic_names(self) -> list[str]:
        names = [f"ar{i + 1}" for i in range(self.order)]
        return names + [f"refl{i + 1}" for i in range(self.order)] if self.reflection else names


class AutocorrelationFeatures(PerChannelFeatures):
    """Autocorrelation at chosen lags plus the height and lag of the strongest periodic peak.

    The peak search ignores lags shorter than ``min_period`` seconds, so it captures cadence
    (e.g. step frequency) rather than smoothness.

    Args:
        fs: Sampling rate of the windows in Hz (required; feature specs and evaluations pass the windows' rate).
            Lags in seconds are converted to samples with it.
        lags: Lags in seconds at which the autocorrelation is reported.
        min_period: Shortest period (s) considered for the peak.
        max_period: Longest period (s) considered for the peak; capped at half the window.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        *,
        fs: float,
        lags: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
        min_period: float = 0.2,
        max_period: float = 2.5,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.lags = lags
        self.min_period = min_period
        self.max_period = max_period
        self.channel_names = channel_names

    def _lag_samples(self) -> list[int]:
        return [min(max(1, round(lag * self.fs)), self.n_timesteps_ - 1) for lag in self.lags]

    def _per_channel(self, X: FloatArray) -> FloatArray:
        n, c, t = X.shape
        lo = max(1, round(self.min_period * self.fs))
        hi = max(lo + 1, min(round(self.max_period * self.fs), t // 2))
        r = autocorrelation(X.reshape(n * c, t), max(hi, *self._lag_samples()))
        peak = r[:, lo : hi + 1]
        feats = [r[:, lag] for lag in self._lag_samples()]
        feats += [peak.max(axis=1), (peak.argmax(axis=1) + lo) / self.fs]
        return np.stack(feats, axis=1).reshape(n, c, -1)

    def _statistic_names(self) -> list[str]:
        return [*(f"acf_{lag:g}s" for lag in self.lags), "acf_peak", "acf_peak_period"]
