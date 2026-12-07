from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pytest

from har_datasets.features import WaveformFeatures
from har_datasets.features.waveform import WAVEFORM_FEATURES, l_moments, teager_kaiser


def _l_moment(x: np.ndarray, r: int) -> float:
    """The r-th sample L-moment from its definition: over every subset of r samples (Hosking, 1990)."""
    s = np.sort(x)
    total = sum(
        sum((-1) ** k * comb(r - 1, k) * s[idx[r - 1 - k]] for k in range(r))
        for idx in itertools.combinations(range(len(s)), r)
    )
    return total / (r * comb(len(s), r))


def test_l_moments_match_their_definition(walk):
    for x in walk.reshape(-1, walk.shape[2])[:4, :11]:
        np.testing.assert_allclose(l_moments(x), [_l_moment(x, r) for r in range(1, 5)], rtol=1e-9, atol=1e-12)


def test_waveform_matches_its_definition(walk):
    x = walk[:6]
    F = WaveformFeatures(fs=50).fit_transform(x).reshape(6, 3, -1)
    for w, rows in zip(x, F, strict=True):
        for series, row in zip(w, rows, strict=True):
            c = series - series.mean()
            peak, rms, mean_abs = np.abs(c).max(), np.sqrt((c**2).mean()), np.abs(c).mean()
            lam = l_moments(c)[1:]  # checked against their definition above
            psi = np.array([c[t] ** 2 - c[t - 1] * c[t + 1] for t in range(1, len(c) - 1)]) * 50**2
            expected = [peak / rms, peak / mean_abs, rms / mean_abs, peak / np.mean(np.sqrt(np.abs(c))) ** 2,
                        lam[0], lam[1] / lam[0], lam[2] / lam[0], psi.mean(), psi.std()]  # fmt: skip
            np.testing.assert_allclose(row, expected, rtol=1e-9)


def test_teager_kaiser_of_a_sine():
    t = np.arange(1000) / 100
    a, w = 2.0, 2 * np.pi * 3
    psi = teager_kaiser(a * np.sin(w * t)) * 100**2
    np.testing.assert_allclose(psi, (a * 100 * np.sin(w / 100)) ** 2, rtol=1e-9)  # exactly A^2 sin^2(w / fs) fs^2
    assert psi.mean() == pytest.approx((a * w) ** 2, rel=0.02)  # sin(w / fs) is near w / fs


def test_waveform_offsets_constants_and_checks():
    x = np.random.default_rng(0).standard_normal((2, 3, 32))
    f = WaveformFeatures(fs=20)
    np.testing.assert_allclose(f.fit_transform(x + 9.81), f.fit_transform(x), rtol=1e-9, atol=1e-9)
    assert np.allclose(f.fit_transform(np.ones((1, 1, 32))), 0)
    assert len(WaveformFeatures(fs=20).fit(x).get_feature_names_out()) == 3 * len(WAVEFORM_FEATURES)
    with pytest.raises(ValueError, match="Unknown waveform"):
        WaveformFeatures(fs=20, features=["crest"]).fit(x)
    with pytest.raises(ValueError, match="four samples"):
        WaveformFeatures(fs=20).fit(np.zeros((1, 1, 3)))
