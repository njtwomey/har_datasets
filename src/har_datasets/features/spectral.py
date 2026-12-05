"""Frequency-domain features from the per-window power spectrum."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from functools import cached_property

import numpy as np
from scipy.signal import get_window

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

_EPS = 1e-12


class _Spectrum:
    """Windowed (tapered) one-sided power spectrum without the DC bin."""

    def __init__(self, X: FloatArray, fs: float, taper: str) -> None:
        n = X.shape[2]
        w = get_window(taper, n) if taper != "boxcar" else np.ones(n)
        centred = (X - X.mean(axis=2, keepdims=True)) * w
        self.power: FloatArray = (np.abs(np.fft.rfft(centred, axis=2)) ** 2)[..., 1:]
        self.freqs: FloatArray = np.fft.rfftfreq(n, d=1.0 / fs)[1:]
        self.n = n

    @cached_property
    def total(self) -> FloatArray:
        return self.power.sum(axis=2)

    @cached_property
    def pmf(self) -> FloatArray:
        return self.power / np.where(self.total > 0, self.total, 1.0)[..., None]

    @cached_property
    def centroid(self) -> FloatArray:
        return (self.pmf * self.freqs).sum(axis=2)


def _rolloff(s: _Spectrum, fraction: float = 0.85) -> FloatArray:
    cdf = np.cumsum(s.pmf, axis=2)
    idx = np.minimum((cdf < fraction).sum(axis=2), len(s.freqs) - 1)
    return s.freqs[idx]


def _flatness(s: _Spectrum) -> FloatArray:
    p = s.power + _EPS
    return np.exp(np.log(p).mean(axis=2)) / p.mean(axis=2)


#: name -> function of the spectrum returning ``(n_windows, n_channels)``
SPECTRAL_STATISTICS: dict[str, Callable[[_Spectrum], FloatArray]] = {
    "log_power": lambda s: np.log1p(s.total / s.n),
    "dominant_freq": lambda s: s.freqs[s.power.argmax(axis=2)],
    "dominant_ratio": lambda s: s.pmf.max(axis=2),
    "centroid": lambda s: s.centroid,
    "spread": lambda s: np.sqrt((s.pmf * (s.freqs - s.centroid[..., None]) ** 2).sum(axis=2)),
    "entropy": lambda s: -(s.pmf * np.log(s.pmf + _EPS)).sum(axis=2) / np.log(max(len(s.freqs), 2)),
    "rolloff": _rolloff,
    "flatness": _flatness,
}


class SpectralFeatures(PerChannelFeatures):
    """Per-channel spectral shape statistics and band log-energies.

    Args:
        fs: Sampling rate in Hz. Frequencies are reported in Hz (cycles/sample if ``None``).
        statistics: Names from :data:`SPECTRAL_STATISTICS`; all by default.
        bands: Band edges in Hz, e.g. ``[0.3, 1, 3, 8, 20]`` gives four bands. If ``None``, ``n_bands``
            log-spaced bands spanning the spectrum are used.
        n_bands: Number of automatic bands when ``bands`` is ``None``; ``0`` disables band energies.
        taper: Window function applied before the FFT (any :func:`scipy.signal.get_window` name).
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        fs: float | None = None,
        statistics: Sequence[str] | None = None,
        bands: Sequence[float] | None = None,
        n_bands: int = 6,
        taper: str = "hann",
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.statistics = statistics
        self.bands = bands
        self.n_bands = n_bands
        self.taper = taper
        self.channel_names = channel_names

    def _selected(self) -> list[str]:
        names = list(self.statistics) if self.statistics is not None else list(SPECTRAL_STATISTICS)
        unknown = sorted(set(names) - set(SPECTRAL_STATISTICS))
        if unknown:
            raise ValueError(f"Unknown spectral statistics {unknown}; available: {sorted(SPECTRAL_STATISTICS)}")
        return names

    def _band_edges(self) -> FloatArray:
        fs = self.fs or 1.0
        nyquist = fs / 2
        if self.bands is not None:
            return np.asarray(self.bands, dtype=np.float64)
        if self.n_bands <= 0:
            return np.zeros(0)
        lowest = fs / self.n_timesteps_
        return np.geomspace(lowest, nyquist, self.n_bands + 1)

    def _per_channel(self, X: FloatArray) -> FloatArray:
        s = _Spectrum(X, self.fs or 1.0, self.taper)
        feats = [SPECTRAL_STATISTICS[name](s) for name in self._selected()]
        edges = self._band_edges()
        for lo, hi in itertools.pairwise(edges):
            mask = (s.freqs >= lo) & (s.freqs < hi)
            feats.append(np.log1p(s.power[..., mask].sum(axis=2) / s.n))
        return np.stack(feats, axis=2)

    def _statistic_names(self) -> list[str]:
        edges = self._band_edges()
        bands = [f"band_{lo:.3g}-{hi:.3g}" for lo, hi in itertools.pairwise(edges)]
        return [*self._selected(), *bands]
