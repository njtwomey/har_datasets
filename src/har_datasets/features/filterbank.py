"""Filter-bank features: Butterworth band decompositions and cepstral coefficients."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy.signal import butter, get_window, sosfiltfilt

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures


def default_band_edges(fs: float, n_bands: int, lowest: float = 0.3) -> FloatArray:
    """Log-spaced band edges from ``lowest`` Hz to 90% of Nyquist."""
    return np.geomspace(lowest, 0.45 * fs, n_bands + 1)


class FilterBankFeatures(PerChannelFeatures):
    """Split each channel into frequency bands with zero-phase Butterworth filters and summarise each band.

    The first band is a low-pass below the first edge (posture / gravity), the rest are band-passes.

    Args:
        fs: Sampling rate in Hz.
        bands: Band edges in Hz; defaults to :func:`default_band_edges`.
        n_bands: Number of band-pass bands when ``bands`` is None.
        order: Butterworth order.
        statistics: Per-band statistics: ``log_energy``, ``std``, ``mean_abs``, ``max_abs``.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    STATS = ("log_energy", "std", "mean_abs", "max_abs")

    def __init__(
        self,
        fs: float = 50.0,
        bands: Sequence[float] | None = None,
        n_bands: int = 5,
        order: int = 4,
        statistics: Sequence[str] = ("log_energy", "std"),
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.bands = bands
        self.n_bands = n_bands
        self.order = order
        self.statistics = statistics
        self.channel_names = channel_names

    def _edges(self) -> FloatArray:
        return (
            np.asarray(self.bands, dtype=np.float64)
            if self.bands is not None
            else default_band_edges(self.fs, self.n_bands)
        )

    def _filters(self) -> list[tuple[str, np.ndarray]]:
        edges = self._edges()
        filters = [(f"0-{edges[0]:.3g}Hz", butter(self.order, edges[0], "low", fs=self.fs, output="sos"))]
        filters += [
            (f"{lo:.3g}-{hi:.3g}Hz", butter(self.order, (lo, hi), "band", fs=self.fs, output="sos"))
            for lo, hi in itertools.pairwise(edges)
        ]
        return filters

    def _per_channel(self, X: FloatArray) -> FloatArray:
        feats = []
        for _, sos in self._filters():
            padlen = min(3 * (2 * len(sos) + 1), X.shape[2] - 1)
            y = sosfiltfilt(sos, X, axis=2, padlen=padlen)
            feats += [_band_statistic(s, y) for s in self.statistics]
        return np.stack(feats, axis=2)

    def _statistic_names(self) -> list[str]:
        return [f"fb_{band}_{s}" for band, _ in self._filters() for s in self.statistics]


def _band_statistic(name: str, y: FloatArray) -> FloatArray:
    """One statistic of a band-filtered signal along the time axis."""
    out: FloatArray
    match name:
        case "log_energy":
            out = np.log1p((y**2).mean(axis=2))
        case "std":
            out = y.std(axis=2)
        case "mean_abs":
            out = np.abs(y).mean(axis=2)
        case "max_abs":
            out = np.abs(y).max(axis=2)
        case _:
            raise ValueError(f"Unknown filter-bank statistic {name!r}; available: {FilterBankFeatures.STATS}")
    return out


def dct_matrix(n_in: int, n_out: int) -> FloatArray:
    """The first ``n_out`` rows of the orthonormal DCT-II matrix of size ``n_in``.

    ``x @ dct_matrix(n, k).T`` equals ``scipy.fft.dct(x, type=2, norm="ortho")[..., :k]`` up to rounding.

    Example:
        >>> import numpy as np
        >>> from scipy.fft import dct
        >>> x = np.arange(6.0)
        >>> bool(np.allclose(x @ dct_matrix(6, 3).T, dct(x, type=2, norm="ortho")[:3]))
        True
    """
    k = np.arange(min(n_out, n_in))[:, None]
    i = np.arange(n_in)[None, :]
    out: FloatArray = np.cos(np.pi * k * (2 * i + 1) / (2 * n_in)) * np.sqrt(2.0 / n_in)
    out[0] /= np.sqrt(2.0)
    return out


def _mel(f: FloatArray) -> FloatArray:
    out: FloatArray = 2595.0 * np.log10(1.0 + f / 700.0)
    return out


def _inv_mel(m: FloatArray) -> FloatArray:
    out: FloatArray = 700.0 * (10 ** (m / 2595.0) - 1.0)
    return out


class CepstralFeatures(PerChannelFeatures):
    """Cepstral coefficients: triangular filter-bank log energies followed by a DCT (MFCC-style).

    For inertial signals a linear frequency scale is usually more appropriate than mel.

    Args:
        fs: Sampling rate in Hz.
        n_filters: Number of triangular filters.
        n_coefficients: Number of DCT coefficients kept (including c0).
        scale: ``"linear"`` or ``"mel"`` spacing of the filters.
        fmin: Lowest filter edge in Hz.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        fs: float = 50.0,
        n_filters: int = 16,
        n_coefficients: int = 8,
        scale: Literal["linear", "mel"] = "linear",
        fmin: float = 0.2,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.n_filters = n_filters
        self.n_coefficients = n_coefficients
        self.scale = scale
        self.fmin = fmin
        self.channel_names = channel_names

    def _filterbank(self, freqs: FloatArray) -> FloatArray:
        lo, hi = self.fmin, self.fs / 2
        if self.scale == "mel":
            points = _inv_mel(np.linspace(_mel(np.array(lo)), _mel(np.array(hi)), self.n_filters + 2))
        else:
            points = np.linspace(lo, hi, self.n_filters + 2)
        bank = np.zeros((self.n_filters, len(freqs)))
        for i in range(self.n_filters):
            left, centre, right = points[i : i + 3]
            up = (freqs - left) / (centre - left)
            down = (right - freqs) / (right - centre)
            bank[i] = np.clip(np.minimum(up, down), 0.0, None)
        return bank

    def _per_channel(self, X: FloatArray) -> FloatArray:
        n = X.shape[2]
        taper = get_window("hann", n)
        power = np.abs(np.fft.rfft((X - X.mean(axis=2, keepdims=True)) * taper, axis=2)) ** 2 / n
        freqs = np.fft.rfftfreq(n, 1.0 / self.fs)
        # einsum with explicit matrices rather than BLAS / scipy.fft.dct, whose rounding depends on how many
        # rows are transformed together: a window's features must not depend on the other windows in the batch
        energies = np.log(np.einsum("ncf,kf->nck", power, self._filterbank(freqs)) + 1e-10)
        out: FloatArray = np.einsum("nck,jk->ncj", energies, dct_matrix(self.n_filters, self.n_coefficients))
        return out

    def _statistic_names(self) -> list[str]:
        return [f"cc{i}" for i in range(min(self.n_coefficients, self.n_filters))]
