"""Peak detection features (counts, heights, prominences, intervals, widths)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import find_peaks

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures

_NAMES = ("peak_rate", "peak_height_mean", "peak_height_std", "prominence_mean", "interval_mean", "interval_cv",
          "width_mean", "valley_rate")  # fmt: skip


def _peak_stats(x: FloatArray, fs: float, prominence: float, distance: int) -> list[float]:
    """Peak statistics for one series; ``prominence`` is in units of the series' standard deviation."""
    sd = x.std()
    if sd < 1e-8:
        return [0.0] * len(_NAMES)
    z = (x - x.mean()) / sd
    duration = len(x) / fs
    peaks, props = find_peaks(z, prominence=prominence, distance=distance, width=0)
    valleys, _ = find_peaks(-z, prominence=prominence, distance=distance)
    if len(peaks) == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len(valleys) / duration]
    heights = x[peaks]
    intervals = np.diff(peaks) / fs
    interval_mean = float(intervals.mean()) if len(intervals) else 0.0
    interval_cv = float(intervals.std() / interval_mean) if len(intervals) > 1 and interval_mean > 0 else 0.0
    return [
        len(peaks) / duration,
        float(heights.mean()),
        float(heights.std()),
        float(props["prominences"].mean() * sd),
        interval_mean,
        interval_cv,
        float(props["widths"].mean() / fs),
        len(valleys) / duration,
    ]


class PeakFeatures(PerChannelFeatures):
    """Per-channel peak statistics from :func:`scipy.signal.find_peaks`.

    Rates are per second, intervals and widths in seconds, heights and prominences in signal units.
    Detection runs on the standardised signal so ``prominence`` is relative to each window's spread.

    Args:
        fs: Sampling rate in Hz.
        prominence: Minimum prominence in standard deviations.
        min_distance: Minimum time between peaks in seconds.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(
        self,
        fs: float = 1.0,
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
        flat = X.reshape(n * c, t)
        out = np.array([_peak_stats(row, self.fs, self.prominence, distance) for row in flat])
        return out.reshape(n, c, len(_NAMES))

    def _statistic_names(self) -> list[str]:
        return list(_NAMES)
