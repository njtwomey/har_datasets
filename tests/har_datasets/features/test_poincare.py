from __future__ import annotations

import numpy as np
import pytest

from har_datasets.features import PoincareFeatures
from har_datasets.features.poincare import POINCARE_STATISTICS, poincare


def _poincare(x: np.ndarray, lag: int) -> list[float]:
    a, b = x[:-lag], x[lag:]
    sd1, sd2 = np.std((b - a) / np.sqrt(2)), np.std((b + a) / np.sqrt(2))
    d2 = (b - a) ** 2 / 2  # squared distances from the identity line
    guzik = d2[b > a].sum() / d2[b != a].sum()
    porta = (b < a).sum() / (b != a).sum()
    return [sd1, sd2, sd1 / sd2, guzik, porta]


def test_poincare_matches_its_definition(walk):
    x = walk.reshape(-1, walk.shape[2])[:10]
    for lag in [1, 3, 20]:
        np.testing.assert_allclose(poincare(x, lag), [_poincare(r, lag) for r in x], rtol=1e-10)


def test_sd1_and_sd2_of_an_autoregression():
    rng = np.random.default_rng(0)
    phi, x = 0.6, np.zeros(200_000)
    noise = rng.standard_normal(len(x))
    for t in range(1, len(x)):
        x[t] = phi * x[t - 1] + noise[t]
    var = 1 / (1 - phi**2)
    sd1, sd2, *_ = poincare(x, 1)
    assert sd1 == pytest.approx(np.sqrt(var * (1 - phi)), rel=0.01)
    assert sd2 == pytest.approx(np.sqrt(var * (1 + phi)), rel=0.01)


def test_asymmetry_of_a_sawtooth():
    rises_slowly = np.tile(np.arange(10.0), 20)  # creeps up, drops at once
    slow, fast = poincare(rises_slowly, 1), poincare(rises_slowly[::-1], 1)
    assert slow[3] < 0.2 and slow[4] < 0.2  # the rises hold little of the squared distance, and few points fall
    assert fast[3] > 0.8 and fast[4] > 0.8
    assert poincare(np.ones(10), 1).tolist() == [0, 0, 0, 0.5, 0.5]


def test_poincare_names_and_lags():
    f = PoincareFeatures(fs=50, lags=[0, 0.1, 10], channel_names=["x"]).fit(np.zeros((1, 1, 64)))
    assert f._lag_samples() == [1, 5, 63]
    names = list(f.get_feature_names_out())
    assert len(names) == 3 * len(POINCARE_STATISTICS) and names[:2] == ["x__sd1_0s", "x__sd2_0s"]
    with pytest.raises(ValueError, match="lags"):
        PoincareFeatures(fs=50, lags=[]).fit(np.zeros((1, 1, 64)))
