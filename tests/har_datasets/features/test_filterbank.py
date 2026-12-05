from __future__ import annotations

import numpy as np
from scipy.fft import dct

from har_datasets.features import (
    CepstralFeatures,
    FilterBankFeatures,
)
from har_datasets.features.filterbank import dct_matrix

FS = 50.0


def test_filterbank_energy_is_in_the_right_band(sines):
    fb = FilterBankFeatures(fs=FS, bands=[0.5, 1.5, 3.0, 10.0], statistics=["log_energy"]).fit(sines)
    F = fb.transform(sines).reshape(10, 6, -1)
    assert (F[:, :, 2] > F[:, :, [0, 1, 3]].max(axis=2)).all()  # 2 Hz lies in 1.5-3 Hz


def test_cepstral_names_match_columns_when_fewer_filters_than_coefficients(sines):
    cc = CepstralFeatures(fs=FS, n_filters=4, n_coefficients=8)
    F = cc.fit_transform(sines)
    assert F.shape == (10, 6 * 4) == (10, len(cc.get_feature_names_out()))


def test_dct_matrix_matches_scipy():
    x = np.random.default_rng(0).standard_normal((5, 16))
    np.testing.assert_allclose(x @ dct_matrix(16, 8).T, dct(x, type=2, norm="ortho", axis=1)[:, :8], atol=1e-12)
    assert dct_matrix(4, 8).shape == (4, 4)
