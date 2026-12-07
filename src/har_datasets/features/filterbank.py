"""Filter-bank features: Butterworth band decompositions and cepstral coefficients."""

from __future__ import annotations

import functools
import itertools
import warnings
from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import butter, sosfiltfilt

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures
from har_datasets.transforms.taper import TaperName, taper_weights


def resolvable(duration: float) -> float:
    """The lowest frequency (Hz) a window of ``duration`` seconds measures: two cycles must fit in it."""
    return 2.0 / duration


#: windows up to this many samples are filtered by one matrix product per band (faster); longer ones by sosfiltfilt
MATRIX_MAX_SAMPLES = 384


@functools.lru_cache(maxsize=64)
def zero_phase_matrix(sos: tuple[tuple[float, ...], ...], length: int) -> FloatArray:
    """The zero-phase filter ``sosfiltfilt(sos, x, padlen=...)`` of a window of ``length`` samples, as a matrix.

    Forward-backward filtering with odd padding is linear in the window, so it is ``x @ R`` with row ``j`` of ``R`` the
    filtered unit impulse at ``j``. One matrix product per band then filters every window, several times faster than
    running the filter on each, and equal to it within rounding (about 1e-13). Cached (read-only) per filter and length.

    Args:
        sos: Second-order sections (as nested tuples, to be hashable).
        length: Window length in samples.

    Example:
        >>> import numpy as np
        >>> from scipy.signal import butter, sosfiltfilt
        >>> sos = butter(4, (1.0, 3.0), "band", fs=50, output="sos")
        >>> x = np.random.default_rng(0).standard_normal(128)
        >>> R = zero_phase_matrix(tuple(map(tuple, sos)), 128)
        >>> bool(np.allclose(x @ R, sosfiltfilt(sos, x, padlen=_padlen(len(sos), 128)), atol=1e-12))
        True
    """
    sections = np.asarray(sos, dtype=np.float64)
    out: FloatArray = sosfiltfilt(sections, np.eye(length), axis=1, padlen=_padlen(len(sections), length))
    out.flags.writeable = False
    return out


def _padlen(n_sections: int, length: int) -> int:
    """``sosfiltfilt``'s default padding, shortened to fit a window of ``length`` samples."""
    return min(3 * (2 * n_sections + 1), length - 1)


def default_band_edges(fs: float, n_bands: int, duration: float | None = None, lowest: float = 0.3) -> FloatArray:
    """Log-spaced band edges from the lowest frequency a window resolves to 90% of Nyquist.

    Args:
        fs: Sampling rate in Hz.
        n_bands: Number of bands (edges: one more).
        duration: Window length in seconds: the lowest edge is at least :func:`resolvable` (``2 / duration`` Hz).
        lowest: Lowest edge in Hz for long windows.

    Raises:
        ValueError: If the windows are too short for any band below 90% of Nyquist.

    Example:
        >>> default_band_edges(50, 5, duration=2.56).round(2).tolist()  # 2.56 s windows: from 0.78 Hz
        [0.78, 1.53, 3.0, 5.87, 11.49, 22.5]
    """
    low = lowest if duration is None else max(lowest, resolvable(duration))
    high = 0.45 * fs
    if low >= high:
        where = "" if duration is None else f" (the lowest that {duration:g} s windows resolve)"
        raise ValueError(
            f"No filter bank fits between {low:.3g} Hz{where} and 90% of Nyquist ({high:.3g} Hz at {fs:g} Hz)"
        )
    return np.geomspace(low, high, n_bands + 1)


class FilterBankFeatures(PerChannelFeatures):
    """Split each channel into frequency bands with zero-phase Butterworth filters and summarise each band.

    The first band is a low-pass below the first edge (posture / gravity), the rest are band-passes. A window of
    ``d`` seconds cannot tell apart frequencies below about ``2 / d`` Hz (two cycles must fit in it), so the
    default edges start there (0.78 Hz for 2.56 s windows), and edges given below it raise a warning: measure low
    bands on whole sessions instead, with a ``Bandpass`` step and ``into=``.

    Args:
        fs: Sampling rate of the windows in Hz (required; feature specs and evaluations pass the windows' rate).
        bands: Band edges in Hz; defaults to :func:`default_band_edges` for the window length.
        n_bands: Number of band-pass bands when ``bands`` is None.
        order: Butterworth order.
        statistics: Per-band statistics: ``log_energy``, ``std``, ``mean_abs``, ``max_abs``.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    STATS = ("log_energy", "std", "mean_abs", "max_abs")

    def __init__(
        self,
        *,
        fs: float,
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

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape; warn if ``bands`` start below what the windows resolve.

        Raises:
            ValueError: If the windows are too short for the default bands.
        """
        super().fit(X, y)
        edges = self._edges()
        floor = resolvable(self.n_timesteps_ / self.fs)
        if self.bands is not None and edges[0] < floor:
            warnings.warn(
                f"FilterBankFeatures: band edges below {floor:.3g} Hz are not resolvable in windows of "
                f"{self.n_timesteps_ / self.fs:g} s (fewer than two cycles fit); measure low bands on whole sessions, "
                "e.g. with a Bandpass step and into=",
                UserWarning,
                stacklevel=2,
            )
        return self

    def _edges(self) -> FloatArray:
        if self.bands is not None:
            return np.asarray(self.bands, dtype=np.float64)
        return default_band_edges(self.fs, self.n_bands, self.n_timesteps_ / self.fs)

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
        length = X.shape[2]
        for _, sos in self._filters():
            if length <= MATRIX_MAX_SAMPLES:
                # one product per window ((channels x T) @ (T x T)), so a window's features do not depend on the
                # other windows of the batch
                y = X @ zero_phase_matrix(tuple(map(tuple, sos.tolist())), length)
            else:
                y = sosfiltfilt(sos, X, axis=2, padlen=_padlen(len(sos), length))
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
        fs: Sampling rate of the windows in Hz (required; feature specs and evaluations pass the windows' rate).
        n_filters: Number of triangular filters.
        n_coefficients: Number of DCT coefficients kept (including c0).
        scale: ``"linear"`` or ``"mel"`` spacing of the filters.
        fmin: Lowest filter edge in Hz.
        taper: Window function applied before the FFT (see :mod:`har_datasets.transforms.taper`).
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        *,
        fs: float,
        n_filters: int = 16,
        n_coefficients: int = 8,
        scale: Literal["linear", "mel"] = "linear",
        fmin: float = 0.2,
        taper: TaperName = "hann",
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.n_filters = n_filters
        self.n_coefficients = n_coefficients
        self.scale = scale
        self.fmin = fmin
        self.taper = taper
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
        weights = taper_weights(self.taper, n, normalise=False)
        power = np.abs(np.fft.rfft((X - X.mean(axis=2, keepdims=True)) * weights, axis=2)) ** 2 / n
        freqs = np.fft.rfftfreq(n, 1.0 / self.fs)
        # einsum with explicit matrices rather than BLAS / scipy.fft.dct, whose rounding depends on how many
        # rows are transformed together: a window's features must not depend on the other windows in the batch
        energies = np.log(np.einsum("ncf,kf->nck", power, self._filterbank(freqs)) + 1e-10)
        out: FloatArray = np.einsum("nck,jk->ncj", energies, dct_matrix(self.n_filters, self.n_coefficients))
        return out

    def _statistic_names(self) -> list[str]:
        return [f"cc{i}" for i in range(min(self.n_coefficients, self.n_filters))]
