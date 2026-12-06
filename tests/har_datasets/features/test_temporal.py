from __future__ import annotations

import numpy as np
import pytest

from har_datasets.features import TemporalFeatures
from har_datasets.features.temporal import TEMPORAL_FEATURES

FS = 50.0


def _longest(mask: np.ndarray) -> float:
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best / len(mask)


def _loops(x: np.ndarray) -> dict[str, float]:
    """Every temporal feature of one series, written out sample by sample."""
    d, d2, xm = np.diff(x), np.diff(x, 2), x - x.mean()
    return {
        "zero_crossing_rate": np.sum(x[1:] * x[:-1] < 0) / (len(x) - 1) * FS,
        "mean_crossing_rate": np.sum(xm[1:] * xm[:-1] < 0) / (len(x) - 1) * FS,
        "slope_sign_change_rate": np.sum(d[1:] * d[:-1] < 0) / (len(d) - 1) * FS,
        "waveform_length": np.abs(d).sum() / (len(x) / FS),
        "mean_abs_diff": np.abs(d).mean() * FS,
        "max_abs_diff": np.abs(d).max() * FS,
        "mean_abs_second_diff": np.abs(d2).mean() * FS**2,
        "longest_above_mean": _longest(x > x.mean()),
        "longest_below_mean": _longest(x < x.mean()),
        "argmax_position": np.argmax(x) / len(x),
        "argmin_position": np.argmin(x) / len(x),
        "trend_slope": np.polyfit(np.arange(len(x)) / FS, x, 1)[0],
    }


def test_every_temporal_feature_matches_a_loop(walk):
    ext = TemporalFeatures(fs=FS).fit(walk)
    out = ext.transform(walk).reshape(*walk.shape[:2], -1)
    names = ext._selected()
    expected = [[_loops(walk[i, c]) for c in range(walk.shape[1])] for i in range(len(walk))]
    assert set(expected[0][0]) == set(TEMPORAL_FEATURES)
    for name in names:
        want = np.array([[e[name] for e in row] for row in expected])
        np.testing.assert_allclose(out[:, :, names.index(name)], want, rtol=1e-9, atol=1e-12, err_msg=name)


def test_sampling_rate_is_required():
    with pytest.raises(TypeError, match="fs"):
        TemporalFeatures()
