from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import get_window, periodogram
from scipy.stats import gmean

from har_datasets import features as F
from har_datasets.features.spectral import SPECTRAL_STATISTICS


def test_spectral_dominant_frequency():
    fs, t = 50.0, np.arange(256) / 50.0
    x = np.sin(2 * np.pi * 5.0 * t)[None, None, :]
    f = F.SpectralFeatures(fs=fs, statistics=["dominant_freq"], n_bands=0).fit(x)
    assert f.transform(x)[0, 0] == pytest.approx(5.0, abs=fs / 256)


@pytest.mark.parametrize("length", [128, 127])  # with and without a Nyquist bin
def test_spectrum_matches_scipy_periodogram(walk, length):
    fs, X = 50.0, walk[..., :length]
    ext = F.SpectralFeatures(fs=fs, n_bands=0).fit(X)
    out = ext.transform(X).reshape(*X.shape[:2], -1)
    names = list(SPECTRAL_STATISTICS)
    f, P = periodogram(X, fs=fs, window="hann", detrend="constant", scaling="spectrum", axis=2)
    f, P = f[1:], P[..., 1:]  # without DC
    pmf = P / P.sum(axis=2, keepdims=True)
    centroid = (pmf * f).sum(axis=2)
    cdf = np.cumsum(pmf, axis=2)
    taper_sum = get_window("hann", length).sum()
    expected = {
        "log_power": np.log1p(P.sum(axis=2) * taper_sum**2 / length),
        "dominant_freq": f[P.argmax(axis=2)],
        "dominant_ratio": pmf.max(axis=2),
        "centroid": centroid,
        "spread": np.sqrt((pmf * (f - centroid[..., None]) ** 2).sum(axis=2)),
        "entropy": -(pmf * np.log(pmf)).sum(axis=2) / np.log(len(f)),
        "rolloff": f[np.minimum((cdf < 0.85).sum(axis=2), len(f) - 1)],
        "flatness": gmean(P, axis=2) / P.mean(axis=2),
    }
    assert set(expected) == set(names)
    for name, value in expected.items():
        np.testing.assert_allclose(out[:, :, names.index(name)], value, rtol=1e-8, atol=1e-9, err_msg=name)


@pytest.mark.parametrize("fs", [20.0, 50.0, 100.0])
def test_automatic_bands_hold_every_bin_once(fs):
    for length in range(8, 400):
        ext = F.SpectralFeatures(fs=fs, statistics=[], n_bands=6).fit(np.zeros((1, 1, length)))
        held = np.sum(ext._band_masks(), axis=0)
        assert (held == 1).all(), f"{length} samples at {fs} Hz: bins in no band or in two"


@pytest.mark.parametrize(("fs", "length"), [(20.0, 51), (50.0, 128), (50.0, 125)])
def test_band_energies_add_up_to_the_power(walk, fs, length):
    X = walk[..., :length]
    out = F.SpectralFeatures(fs=fs, statistics=["log_power"], n_bands=6).fit(X).transform(X).reshape(40, 3, -1)
    np.testing.assert_allclose(np.expm1(out[..., 1:]).sum(axis=2), np.expm1(out[..., 0]), rtol=1e-10)


def test_the_first_bin_is_in_the_first_band():
    fs, length = 20.0, 51  # 2.55 s at 20 Hz: fs / length lands an ulp above the first bin's frequency
    t = np.arange(length) / fs
    x = np.sin(2 * np.pi * (fs / length) * t)[None, None, :]
    bands = F.SpectralFeatures(fs=fs, statistics=[], n_bands=6).fit(x).transform(x)[0]
    assert bands.argmax() == 0 and bands[0] > 0.5


def test_given_bands_are_closed_at_the_top():
    fs, length = 50.0, 100  # bins every 0.5 Hz, Nyquist at 25 Hz
    ext = F.SpectralFeatures(fs=fs, statistics=[], bands=[1.0, 5.0, 25.0]).fit(np.zeros((1, 1, length)))
    low, high = ext._band_masks()
    freqs = np.arange(1, length // 2 + 1) * fs / length
    assert freqs[low].tolist() == np.arange(1.0, 5.0, 0.5).tolist()  # [1, 5): 5 Hz goes to the next band
    assert freqs[high].tolist() == np.arange(5.0, 25.5, 0.5).tolist()  # [5, 25]: Nyquist included
