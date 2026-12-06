"""Peak detection features (counts, heights, prominences, intervals, widths)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import numpy as np
from scipy.signal import find_peaks

from har_datasets.core.types import FloatArray, IntArray
from har_datasets.features.base import PerChannelFeatures

_NAMES = ("peak_rate", "peak_height_mean", "peak_height_std", "prominence_mean", "interval_mean", "interval_cv",
          "width_mean", "valley_rate")  # fmt: skip


#: peak positions, their prominences and their widths (in samples; empty when not asked for)
type Found = tuple[IntArray, FloatArray, FloatArray]


def _find_public(z: FloatArray, prominence: float, distance: int, widths: bool) -> Found:
    """:func:`scipy.signal.find_peaks` with a prominence and distance condition (and widths at half prominence)."""
    peaks, props = find_peaks(z, prominence=prominence, distance=distance, width=0 if widths else None)
    return peaks, props["prominences"], props["widths"] if widths else np.zeros(0)


try:  # what find_peaks runs, without its checks of the arguments: the same compiled functions in the same order
    from scipy.signal._peak_finding_utils import _local_maxima_1d, _peak_prominences, _select_by_peak_distance
except ImportError:  # pragma: no cover - a SciPy release that renames them: find_peaks, one row at a time
    _FAST = False
else:
    _FAST = True


def _widths(
    z: FloatArray, peaks: IntArray, prominences: FloatArray, left: IntArray, right: IntArray, origin: IntArray
) -> FloatArray:
    """Peak widths at half prominence, as :func:`scipy.signal.peak_widths` computes them, for all peaks at once.

    The crossing points are measured from ``origin`` (the start of each peak's row), so every width is computed
    exactly as on its row alone, wherever the row sits in ``z``.
    """
    height = z[peaks] - prominences * 0.5
    sides = []
    for bound, move in ((left, -1), (right, 1)):
        i = peaks.copy()
        walking = np.flatnonzero((i != bound) & (height < z[i]))
        while len(walking):  # step outwards until the signal drops to the height (or the base is reached)
            i[walking] += move
            walking = walking[(i[walking] != bound[walking]) & (height[walking] < z[i[walking]])]
        below = z[i] < height
        cross = np.zeros(len(i))
        cross[below] = (height[below] - z[i[below]]) / (z[i[below] - move] - z[i[below]])
        sides.append((i - origin).astype(np.float64) - move * cross)
    out: FloatArray = sides[1] - sides[0]
    return out


def _find_rows(
    rows: FloatArray, prominence: float, distance: int, widths: bool
) -> tuple[IntArray, IntArray, FloatArray, FloatArray]:
    """The peaks of every row, as :func:`_find_public` finds them: ``(row, *found)``, by row and then position.

    The rows are searched as one series, each followed by ``distance`` samples of +inf. These keep the rows apart:
    no peak sits at a row's first or last sample, a prominence's search stops at the row's ends (as at a series'
    ends), and peaks of different rows never suppress each other. That gives each row's peaks exactly, except where
    a row has two equally high peaks closer than ``distance``: :func:`scipy.signal.find_peaks` keeps one of them in
    an order that depends on the whole series, so the peaks such rows keep are chosen on the row alone.
    """
    n, t = rows.shape
    if not _FAST:  # pragma: no cover - depends on the SciPy release
        each = [_find_public(r, prominence, distance, widths) for r in rows]
        owner = np.repeat(np.arange(n), [len(f[0]) for f in each])
        return owner, *(np.concatenate([f[i] for f in each]) for i in range(3))  # type: ignore[return-value]
    stride = t + max(distance, 1)
    series = np.full((n, stride), np.inf)
    series[:, :t] = rows
    series = series.ravel()
    candidates = _local_maxima_1d(series)[0]
    candidates = candidates[candidates % stride < t]  # not on a separator
    owner = candidates // stride
    heights = series[candidates]
    keep = _select_by_peak_distance(candidates, heights, float(distance))
    tied = np.zeros(n, dtype=bool)
    for k in range(1, distance):  # equally high candidates of a row within distance of each other
        near = (candidates[k:] - candidates[:-k] < distance) & (owner[k:] == owner[:-k])
        tied[owner[k:][near & (heights[k:] == heights[:-k])]] = True
    bounds = np.searchsorted(owner, np.arange(n + 1))
    for r in np.flatnonzero(tied).tolist():  # as find_peaks would order them, on the row alone
        lo, hi = bounds[r], bounds[r + 1]
        keep[lo:hi] = _select_by_peak_distance(candidates[lo:hi] - r * stride, heights[lo:hi], float(distance))
    peaks = candidates[keep]
    prominences, left, right = _peak_prominences(series, peaks, -1)
    strong = prominence <= prominences
    peaks, prominences = peaks[strong], prominences[strong]
    origin = peaks - peaks % stride
    width = _widths(series, peaks, prominences, left[strong], right[strong], origin) if widths else np.zeros(0)
    return peaks // stride, peaks % stride, prominences, width


def peak_statistics(rows: FloatArray, fs: float, prominence: float, distance: int) -> FloatArray:
    """The statistics of :class:`PeakFeatures` (``_NAMES``) for every row of ``rows`` (``(n, T)`` series).

    Peaks are found on each row standardised to zero mean and unit spread (``prominence`` in standard deviations,
    ``distance`` in samples) as by :func:`scipy.signal.find_peaks`, all rows at once, and every statistic is computed
    for all rows at once.
    """
    n, t = rows.shape
    out = np.zeros((n, len(_NAMES)))
    mean, sd = rows.mean(axis=1), rows.std(axis=1)
    ok = np.flatnonzero(~(sd < 1e-8))  # a flat row has no peaks: all zero
    if not len(ok):
        return out
    z = (rows[ok] - mean[ok, None]) / sd[ok, None]
    owner, peaks, prominences, widths = _find_rows(z, prominence, distance, widths=True)
    valley_owner = _find_rows(-z, prominence, distance, widths=False)[0]
    m = len(ok)
    count = np.bincount(owner, minlength=m)
    has = count > 0
    per = np.maximum(count, 1)
    heights = rows[ok[owner], peaks]
    height_mean = np.bincount(owner, heights, m) / per
    height_var = np.bincount(owner, (heights - height_mean[owner]) ** 2, m) / per
    # intervals between consecutive peaks of the same row
    same = owner[1:] == owner[:-1]
    gaps = (peaks[1:] - peaks[:-1])[same] / fs
    gap_owner = owner[1:][same]
    n_gaps = np.bincount(gap_owner, minlength=m)
    gap_mean = np.bincount(gap_owner, gaps, m) / np.maximum(n_gaps, 1)
    gap_var = np.bincount(gap_owner, (gaps - gap_mean[gap_owner]) ** 2, m) / np.maximum(n_gaps, 1)
    cv_ok = (n_gaps > 1) & (gap_mean > 0)
    duration = t / fs
    stats = np.zeros((m, len(_NAMES)))
    stats[:, 0] = count / duration
    stats[:, 1] = height_mean
    stats[:, 2] = np.sqrt(height_var)
    stats[:, 3] = np.bincount(owner, prominences, m) / per * sd[ok]
    stats[:, 4] = gap_mean
    stats[:, 5] = np.where(cv_ok, np.sqrt(gap_var) / np.where(cv_ok, gap_mean, 1.0), 0.0)
    stats[:, 6] = np.bincount(owner, widths, m) / per / fs
    stats[~has, :7] = 0.0
    stats[:, 7] = np.bincount(valley_owner, minlength=m) / duration
    out[ok] = stats
    return out


class PeakFeatures(PerChannelFeatures):
    """Per-channel peak statistics from :func:`scipy.signal.find_peaks`.

    Rates are per second, intervals and widths in seconds, heights and prominences in signal units.
    Detection runs on the standardised signal so ``prominence`` is relative to each window's spread.

    Args:
        fs: Sampling rate of the windows in Hz (required; feature specs and evaluations pass the windows' rate).
        prominence: Minimum prominence in standard deviations.
        min_distance: Minimum time between peaks in seconds.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    holds_gil: ClassVar[bool] = True  # SciPy's compiled peak search keeps the GIL: parallel batches need processes

    def __init__(
        self,
        *,
        fs: float,
        prominence: float = 0.5,
        min_distance: float = 0.1,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.prominence = prominence
        self.min_distance = min_distance
        self.channel_names = channel_names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        n, c, t = X.shape
        distance = max(1, round(self.min_distance * self.fs))
        out = peak_statistics(X.reshape(n * c, t), self.fs, self.prominence, distance)
        return out.reshape(n, c, len(_NAMES))

    def _statistic_names(self) -> list[str]:
        return list(_NAMES)
