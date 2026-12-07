"""Frequency-domain features from the per-window power spectrum."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from functools import cached_property

import numpy as np

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures
from har_datasets.transforms.taper import TaperName, taper_weights

_EPS = 1e-12


class _Spectrum:
    """One-sided power spectrum of the mean-removed, tapered windows, without the DC bin.

    Every bin but DC and (for an even length) Nyquist also stands for its negative frequency, so its power is
    doubled, as in :func:`scipy.signal.periodogram`; the spectrum then sums to the signal's power.
    """

    def __init__(self, X: FloatArray, fs: float, taper: TaperName) -> None:
        n = X.shape[2]
        w = taper_weights(taper, n, normalise=False)
        centred = (X - X.mean(axis=2, keepdims=True)) * w
        power = np.abs(np.fft.rfft(centred, axis=2)) ** 2
        power[..., 1 : (n + 1) // 2] *= 2.0  # interior bins: not DC, nor the Nyquist bin of an even length
        self.power: FloatArray = power[..., 1:]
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

    Band energies sum the power of the spectrum's bins (multiples of ``fs / n_timesteps``) by band: bin ``k`` is in
    the band ``[lo, hi)`` with ``lo <= k fs / n_timesteps < hi``, and the last band also takes a bin on its upper
    edge. The automatic bands run from the first bin to Nyquist, so together they hold every bin.

    Args:
        fs: Sampling rate of the windows in Hz (required; feature specs and evaluations pass the windows' rate).
            Frequencies are reported in Hz; pass ``fs=1`` for cycles per sample.
        statistics: Names from :data:`SPECTRAL_STATISTICS`; all by default.
        bands: Band edges in Hz, e.g. ``[0.3, 1, 3, 8, 20]`` gives four bands. If ``None``, ``n_bands``
            log-spaced bands spanning the spectrum are used.
        n_bands: Number of automatic bands when ``bands`` is ``None``; ``0`` disables band energies.
        taper: Window function applied before the FFT (see :mod:`har_datasets.transforms.taper`): a
            :func:`scipy.signal.get_window` name such as ``"hann"``, ``"hamming"`` or ``"boxcar"`` (none), or
            ``(name, parameter)``.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        *,
        fs: float,
        statistics: Sequence[str] | None = None,
        bands: Sequence[float] | None = None,
        n_bands: int = 6,
        taper: TaperName = "hann",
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
        if self.bands is not None:
            return np.asarray(self.bands, dtype=np.float64)
        if self.n_bands <= 0:
            return np.zeros(0)
        return np.geomspace(self.fs / self.n_timesteps_, self.fs / 2, self.n_bands + 1)

    def _band_masks(self) -> list[np.ndarray]:
        """Which bins (``1 .. n_timesteps // 2``) each band holds, decided on bin indices.

        Edges are compared in units of the bin spacing, snapped to a whole bin when within rounding of one: an edge
        computed as ``fs / n`` may land an ulp above the first bin, which would then fall in no band.
        """
        n = self.n_timesteps_
        pos = self._band_edges() * n / self.fs
        pos = np.where(np.abs(pos - np.round(pos)) < 1e-6, np.round(pos), pos)
        k = np.arange(1, n // 2 + 1)
        last = len(pos) - 2
        return [
            (k >= lo) & ((k <= hi) if j == last else (k < hi)) for j, (lo, hi) in enumerate(itertools.pairwise(pos))
        ]

    def _per_channel(self, X: FloatArray) -> FloatArray:
        s = _Spectrum(X, self.fs, self.taper)
        feats = [SPECTRAL_STATISTICS[name](s) for name in self._selected()]
        feats += [np.log1p(s.power[..., mask].sum(axis=2) / s.n) for mask in self._band_masks()]
        return np.stack(feats, axis=2)

    def _statistic_names(self) -> list[str]:
        edges = self._band_edges()
        bands = [f"band_{lo:.3g}-{hi:.3g}" for lo, hi in itertools.pairwise(edges)]
        return [*self._selected(), *bands]
