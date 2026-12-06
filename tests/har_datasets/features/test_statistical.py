from __future__ import annotations

import numpy as np
import pytest
import scipy.stats as st

from har_datasets import features as F
from har_datasets.features.statistical import STATISTICS


def test_statistics_values():
    x = np.arange(10, dtype=float)[None, None, :]
    f = F.StatisticalFeatures(statistics=["mean", "min", "max", "median", "range"]).fit(x)
    np.testing.assert_allclose(f.transform(x)[0], [4.5, 0, 9, 4.5, 9])
    with pytest.raises(ValueError):
        F.StatisticalFeatures(statistics=["nope"]).fit_transform(x)


def _histogram_entropy(x: np.ndarray, bins: int = 16) -> float:
    counts, _ = np.histogram(x, bins=bins, range=(x.min(), x.max()))
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum() / np.log(bins))


def test_every_statistic_matches_numpy_and_scipy(walk):
    out = F.StatisticalFeatures().fit(walk).transform(walk).reshape(*walk.shape[:2], -1)
    names = list(STATISTICS)
    expected = {
        "mean": walk.mean(2), "std": walk.std(2), "var": walk.var(2), "cv": walk.std(2) / np.abs(walk.mean(2)),
        "min": walk.min(2), "max": walk.max(2), "range": np.ptp(walk, 2), "median": np.median(walk, 2),
        **{f"q{round(p * 100):02d}": np.quantile(walk, p, axis=2) for p in [0.05, 0.1, 0.25, 0.75, 0.9, 0.95]},
        "iqr": st.iqr(walk, axis=2), "mad": st.median_abs_deviation(walk, axis=2), "rms": np.sqrt((walk**2).mean(2)),
        "skew": st.skew(walk, axis=2), "kurtosis": st.kurtosis(walk, axis=2),
        "histogram_entropy": np.apply_along_axis(_histogram_entropy, 2, walk),
    }  # fmt: skip
    assert set(expected) == set(names)
    for name, value in expected.items():
        np.testing.assert_allclose(out[:, :, names.index(name)], value, rtol=1e-9, atol=1e-12, err_msg=name)
