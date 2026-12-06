from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import find_peaks

from har_datasets.features import PeakFeatures
from har_datasets.features.peaks import peak_statistics

FS = 50.0


def test_peaks_of_a_pure_sine():
    # 2 Hz over 2.56 s: maxima at 0.125 + 0.5 k s and minima at 0.375 + 0.5 k s, five of each
    t = np.arange(128) / FS
    x = (3.0 * np.sin(2 * np.pi * 2.0 * t))[None, None, :]
    ext = PeakFeatures(fs=FS).fit(x)
    out = dict(zip(ext._statistic_names(), ext.transform(x)[0], strict=True))
    assert out["peak_rate"] == pytest.approx(5 / 2.56)
    assert out["valley_rate"] == pytest.approx(5 / 2.56)
    assert out["interval_mean"] == pytest.approx(0.5)
    assert out["interval_cv"] == pytest.approx(0.0, abs=1e-12)
    assert out["peak_height_mean"] == pytest.approx(3.0, rel=0.01)
    assert out["peak_height_std"] < 0.01
    # from trough to crest, but the first crest's left trough is cut off by the window's start (at 0, not -3)
    assert out["prominence_mean"] == pytest.approx((3 + 4 * 6) / 5, rel=0.01)
    # at half prominence: half a period, but a sixth of a second for the first crest (measured at 1.5)
    assert out["width_mean"] == pytest.approx((1 / 6 + 4 * 0.25) / 5, abs=0.005)


def test_peaks_find_the_frequency(sines):
    rate = PeakFeatures(fs=FS).fit_transform(sines)[:, 0]  # peak_rate of channel 0
    np.testing.assert_allclose(rate, 5 / 2.56, atol=1 / 2.56)  # five crests, give or take one from the noise


def _peak_stats_reference(x, fs, prominence, distance):
    """The per-window loop the batched code replaced: find_peaks on one standardised window at a time."""
    sd = x.std()
    if sd < 1e-8:
        return [0.0] * 8
    z = (x - x.mean()) / sd
    duration = len(x) / fs
    peaks, props = find_peaks(z, prominence=prominence, distance=distance, width=0)
    valleys, _ = find_peaks(-z, prominence=prominence, distance=distance)
    if len(peaks) == 0:
        return [0.0] * 7 + [len(valleys) / duration]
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


@pytest.mark.parametrize("distance", [1, 5, 12])
def test_batched_peaks_match_find_peaks_window_by_window(distance):
    rng = np.random.default_rng(0)
    walk = rng.standard_normal((300, 128)).cumsum(axis=1) * 0.2 + rng.standard_normal((300, 128))
    quantised = np.round(walk * 2) / 2  # ties and plateaus, as from a sensor of low resolution
    quantised[:3] = 1.0  # flat windows
    quantised[3, ::7] = 4.0  # equally high peaks closer than the minimum distance
    for rows in (walk, quantised):
        expected = [_peak_stats_reference(x, FS, 0.5, distance) for x in rows]
        np.testing.assert_allclose(peak_statistics(rows, FS, 0.5, distance), expected, rtol=1e-12, atol=1e-12)


def test_peak_features_do_not_depend_on_the_other_windows(walk):
    ext = PeakFeatures(fs=FS).fit(walk)
    whole = ext.transform(walk)
    np.testing.assert_array_equal(np.vstack([ext.transform(walk[i : i + 1]) for i in range(len(walk))]), whole)
