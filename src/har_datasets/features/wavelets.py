"""Discrete wavelet transform features (multilevel decomposition with PyWavelets)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pywt

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

WAVELET_STATISTICS = ("energy", "relative_energy", "std", "mean_abs", "entropy")


class WaveletFeatures(PerChannelFeatures):
    """Statistics of each sub-band of a multilevel DWT (``A<level>``, ``D<level>``, ..., ``D1``).

    Args:
        wavelet: Any discrete wavelet known to PyWavelets (e.g. ``db4``, ``sym5``, ``coif2``, ``haar``).
        level: Decomposition depth; defaults to the maximum useful level (capped at 5).
        statistics: Per-band statistics from :data:`WAVELET_STATISTICS`.
        mode: Signal extension mode (see :func:`pywt.wavedec`).
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        wavelet: str = "db4",
        level: int | None = None,
        statistics: Sequence[str] = ("energy", "relative_energy", "std", "entropy"),
        mode: str = "symmetric",
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.wavelet = wavelet
        self.level = level
        self.statistics = statistics
        self.mode = mode
        self.channel_names = channel_names

    def _level(self) -> int:
        if self.level is not None:
            return self.level
        max_level = int(pywt.dwt_max_level(self.n_timesteps_, pywt.Wavelet(self.wavelet).dec_len))
        return max(1, min(5, max_level))

    def _per_channel(self, X: FloatArray) -> FloatArray:
        coeffs = pywt.wavedec(X, self.wavelet, mode=self.mode, level=self._level(), axis=2)
        energies = [(c**2).sum(axis=2) for c in coeffs]
        total = np.maximum(np.sum(energies, axis=0), 1e-12)
        feats = [
            _band_statistic(s, c, e, total) for c, e in zip(coeffs, energies, strict=True) for s in self.statistics
        ]
        return np.stack(feats, axis=2)

    def _statistic_names(self) -> list[str]:
        level = self._level()
        bands = [f"A{level}", *(f"D{j}" for j in range(level, 0, -1))]
        return [f"{self.wavelet}_{b}_{s}" for b in bands for s in self.statistics]


def _band_statistic(name: str, c: FloatArray, energy: FloatArray, total: FloatArray) -> FloatArray:
    """One statistic of a sub-band's coefficients ``c`` (shape ``(n, channels, k)``)."""
    out: FloatArray
    match name:
        case "energy":
            out = np.log1p(energy / c.shape[2])
        case "relative_energy":
            out = energy / total
        case "std":
            out = c.std(axis=2)
        case "mean_abs":
            out = np.abs(c).mean(axis=2)
        case "entropy":
            p = c**2 / np.maximum(energy, 1e-12)[..., None]
            out = -(p * np.log(p + 1e-12)).sum(axis=2) / np.log(max(c.shape[2], 2))
        case _:
            raise ValueError(f"Unknown wavelet statistic {name!r}; available: {WAVELET_STATISTICS}")
    return out
