from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import lfilter

from har_datasets.features.autoregressive import autocorrelation, burg, yule_walker

linear_model = pytest.importorskip("statsmodels.regression.linear_model")
stattools = pytest.importorskip("statsmodels.tsa.stattools")


def test_ar_estimators_recover_coefficients():
    rng = np.random.default_rng(1)
    a_true = np.array([-0.6, 0.3])  # x[t] - 0.6 x[t-1] + 0.3 x[t-2] = e[t]
    x = lfilter([1.0], [1.0, *a_true], rng.standard_normal((50, 2000)), axis=1)
    for fn in (burg, yule_walker):
        a, k = fn(x, 2)
        np.testing.assert_allclose(a.mean(axis=0), a_true, atol=0.03)
        assert k.shape == (50, 2)


def test_autocorrelation_lag0_is_one(noise):
    r = autocorrelation(noise[:, 0], 5)
    np.testing.assert_allclose(r[:, 0], 1.0)
    assert (np.abs(r) <= 1 + 1e-9).all()


@pytest.mark.filterwarnings("ignore::FutureWarning")  # statsmodels' yule_walker return type is changing
def test_estimators_match_statsmodels(walk):
    x = walk.reshape(-1, walk.shape[2])
    a, _ = burg(x, 4)
    expected = [-linear_model.burg(row - row.mean(), 4, demean=False)[0] for row in x]
    np.testing.assert_allclose(a, expected, rtol=1e-8, atol=1e-10)
    a, k = yule_walker(x, 4)
    np.testing.assert_allclose(a, [-linear_model.yule_walker(row, 4, method="mle")[0] for row in x], atol=1e-10)
    np.testing.assert_allclose(k, [-stattools.pacf(row, nlags=4, method="ywm")[1:] for row in x], atol=1e-10)
    r = autocorrelation(x, 20)
    np.testing.assert_allclose(r, [stattools.acf(row, nlags=20, fft=False) for row in x], atol=1e-12)
