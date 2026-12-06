from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.fft import dct
from scipy.signal import butter, get_window, sosfiltfilt

from har_datasets.features import (
    CepstralFeatures,
    FilterBankFeatures,
)
from har_datasets.features.filterbank import MATRIX_MAX_SAMPLES, dct_matrix, default_band_edges, zero_phase_matrix

FS = 50.0


def test_filterbank_energy_is_in_the_right_band(sines):
    fb = FilterBankFeatures(fs=FS, bands=[1.0, 1.5, 3.0, 10.0], statistics=["log_energy"]).fit(sines)
    F = fb.transform(sines).reshape(10, 6, -1)
    assert (F[:, :, 2] > F[:, :, [0, 1, 3]].max(axis=2)).all()  # 2 Hz lies in 1.5-3 Hz


def test_default_bands_start_at_what_the_window_resolves(sines):
    # 128 samples at 50 Hz are 2.56 s: two cycles of 0.78 Hz fit, of 0.3 Hz not even one
    names = FilterBankFeatures(fs=FS).fit(sines).get_feature_names_out()
    assert names[0] == "ch0__fb_0-0.781Hz_log_energy" and names[2] == "ch0__fb_0.781-1.53Hz_log_energy"
    long = FilterBankFeatures(fs=FS).fit(np.zeros((1, 1, 1000)))  # 20 s windows keep the 0.3 Hz floor
    assert long.get_feature_names_out()[0] == "ch0__fb_0-0.3Hz_log_energy"
    with pytest.warns(UserWarning, match=r"below 0.781 Hz are not resolvable in windows of 2.56 s"):
        FilterBankFeatures(fs=FS, bands=[0.3, 1.0, 3.0]).fit(sines)
    with pytest.raises(ValueError, match="No filter bank fits"):
        FilterBankFeatures(fs=FS).fit(np.zeros((1, 1, 4)))


def test_filterbank_matches_scipy_row_by_row(walk):
    out = FilterBankFeatures(fs=FS).fit(walk).transform(walk).reshape(-1, 12)
    edges = np.geomspace(2 / 2.56, 0.45 * FS, 6)
    filters = [butter(4, edges[0], "low", fs=FS, output="sos")]
    filters += [butter(4, (lo, hi), "band", fs=FS, output="sos") for lo, hi in itertools.pairwise(edges)]
    expected = []
    for x in walk.reshape(-1, walk.shape[2]):
        row = []
        for sos in filters:
            y = sosfiltfilt(sos, x, padlen=min(3 * (2 * len(sos) + 1), len(x) - 1))
            row += [np.log1p((y**2).mean()), y.std()]
        expected.append(row)
    np.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(default_band_edges(FS, 5, duration=2.56), edges)


def test_cepstral_names_match_columns_when_fewer_filters_than_coefficients(sines):
    cc = CepstralFeatures(fs=FS, n_filters=4, n_coefficients=8)
    F = cc.fit_transform(sines)
    assert F.shape == (10, 6 * 4) == (10, len(cc.get_feature_names_out()))


def test_dct_matrix_matches_scipy():
    x = np.random.default_rng(0).standard_normal((5, 16))
    np.testing.assert_allclose(x @ dct_matrix(16, 8).T, dct(x, type=2, norm="ortho", axis=1)[:, :8], atol=1e-12)
    assert dct_matrix(4, 8).shape == (4, 4)


@pytest.mark.parametrize("length", [16, 128, MATRIX_MAX_SAMPLES, 600])
def test_zero_phase_matrix_is_sosfiltfilt(length):
    x = np.random.default_rng(1).standard_normal((7, length))
    for sos in (butter(4, 2.0, "low", fs=FS, output="sos"), butter(4, (1.0, 5.0), "band", fs=FS, output="sos")):
        padlen = min(3 * (2 * len(sos) + 1), length - 1)
        expected = sosfiltfilt(sos, x, axis=1, padlen=padlen)
        np.testing.assert_allclose(x @ zero_phase_matrix(tuple(map(tuple, sos.tolist())), length), expected, atol=1e-12)


def test_filterbank_is_the_same_by_operator_and_by_filtering(walk, monkeypatch):
    fb = FilterBankFeatures(fs=FS).fit(walk)
    fast = fb.transform(walk)
    monkeypatch.setattr("har_datasets.features.filterbank.MATRIX_MAX_SAMPLES", 0)  # sosfiltfilt only
    np.testing.assert_allclose(fb.transform(walk), fast, rtol=1e-10, atol=1e-12)


def _triangles(freqs, points):
    bank = []
    for left, centre, right in zip(points[:-2], points[1:-1], points[2:], strict=True):
        rising = (freqs - left) / (centre - left)
        falling = (right - freqs) / (right - centre)
        bank.append(np.maximum(0.0, np.minimum(rising, falling)))
    return np.array(bank)


@pytest.mark.parametrize("scale", ["linear", "mel"])
def test_cepstral_coefficients_match_a_reference(walk, scale):
    cc = CepstralFeatures(fs=FS, n_filters=10, n_coefficients=6, scale=scale, fmin=0.5).fit(walk)
    n = walk.shape[2]
    freqs = np.fft.rfftfreq(n, 1 / FS)
    if scale == "mel":
        mel = 2595 * np.log10(1 + np.array([0.5, FS / 2]) / 700)
        points = 700 * (10 ** (np.linspace(mel[0], mel[1], 12) / 2595) - 1)
    else:
        points = np.linspace(0.5, FS / 2, 12)
    bank = _triangles(freqs, points)
    expected = []
    for x in walk.reshape(-1, n):
        power = np.abs(np.fft.rfft((x - x.mean()) * get_window("hann", n))) ** 2 / n
        expected.append(dct(np.log(bank @ power + 1e-10), type=2, norm="ortho")[:6])
    np.testing.assert_allclose(cc.transform(walk).reshape(-1, 6), expected, rtol=1e-9, atol=1e-9)
