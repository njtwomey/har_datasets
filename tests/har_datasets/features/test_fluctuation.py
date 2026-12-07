from __future__ import annotations

import numpy as np
import pytest

from har_datasets.features import FluctuationFeatures
from har_datasets.features.fluctuation import dfa_alpha, dfa_fluctuation, hurst_exponent, rescaled_range


def _dfa(x: np.ndarray, n: int) -> float:
    y = np.cumsum(x - x.mean())
    k = len(y) // n
    boxes = [y[i * n : (i + 1) * n] for i in range(k)] + [y[len(y) - (i + 1) * n : len(y) - i * n] for i in range(k)]
    t = np.arange(n)
    residuals = [b - np.polyval(np.polyfit(t, b, 1), t) for b in boxes]
    return float(np.sqrt(np.mean(np.concatenate(residuals) ** 2)))


def _rs(x: np.ndarray, n: int) -> float:
    ratios = []
    for i in range(len(x) // n):
        block = x[i * n : (i + 1) * n]
        walk = np.cumsum(block - block.mean())
        ratios.append((max(walk.max(), 0) - min(walk.min(), 0)) / block.std())
    return float(np.mean(ratios))


def test_fluctuations_match_their_definitions(walk):
    x = walk.reshape(-1, walk.shape[2])[:5]
    scales, sizes = [4, 5, 7, 16, 32], [8, 16, 64]
    np.testing.assert_allclose(dfa_fluctuation(x, scales), [[_dfa(r, n) for n in scales] for r in x], rtol=1e-9)
    np.testing.assert_allclose(rescaled_range(x, sizes), [[_rs(r, n) for n in sizes] for r in x], rtol=1e-9)
    for r, alpha, hurst in zip(x, dfa_alpha(x, scales), hurst_exponent(x, sizes), strict=True):
        assert alpha == pytest.approx(np.polyfit(np.log(scales), np.log([_dfa(r, n) for n in scales]), 1)[0])
        assert hurst == pytest.approx(np.polyfit(np.log(sizes), np.log([_rs(r, n) for n in sizes]), 1)[0])


def test_exponents_of_noise_and_walks():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((40, 1, 1024))
    F = FluctuationFeatures(long=(16, 256), rescaled=(16, 512))
    white, walk = F.fit_transform(noise).mean(axis=0), F.fit_transform(noise.cumsum(axis=2)).mean(axis=0)
    assert 0.4 < white[0] < 0.65 and 0.4 < white[1] < 0.6 and 0.45 < white[2] < 0.7  # R/S is biased up
    assert 1.35 < walk[0] < 1.65 and 1.35 < walk[1] < 1.65 and walk[2] > 0.85


def test_fluctuation_ranges_and_names():
    f = FluctuationFeatures(channel_names=["a"]).fit(np.zeros((1, 1, 128)))
    assert [f._range(n) for n in ["dfa_alpha1", "dfa_alpha2", "hurst_exponent"]] == [(4, 16), (16, 64), (8, 64)]
    assert list(f.get_feature_names_out()) == ["a__dfa_alpha1", "a__dfa_alpha2", "a__hurst_exponent"]
    assert np.allclose(f.transform(np.ones((2, 1, 128))), 0)  # a constant has no fluctuation to scale
    with pytest.raises(ValueError, match="dfa_alpha2 needs at least two box sizes"):
        FluctuationFeatures().fit(np.zeros((1, 1, 32)))
    assert FluctuationFeatures(features=["dfa_alpha1"]).fit_transform(np.zeros((1, 1, 32))).shape == (1, 1)
    with pytest.raises(ValueError, match="Unknown fluctuation"):
        FluctuationFeatures(features=["dfa"]).fit(np.zeros((1, 1, 128)))
