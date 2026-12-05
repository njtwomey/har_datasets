from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from har_datasets.features.autoregressive import autocorrelation, burg, yule_walker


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
