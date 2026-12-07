from __future__ import annotations

import numpy as np
import pytest
from sklearn.pipeline import make_pipeline

from har_datasets.features import StatisticalFeatures, Taper
from har_datasets.features.compute import is_stateless
from har_datasets.transforms import taper, taper_weights


def test_tapers_keep_power_and_take_aliases():
    for name in ["hann", "hamming", "blackman", ("tukey", 0.25), "boxcar"]:
        np.testing.assert_allclose(np.mean(taper_weights(name, 64) ** 2), 1.0)
    np.testing.assert_allclose(taper_weights("hanning", 16), taper_weights("hann", 16))
    np.testing.assert_allclose(taper_weights("none", 16), np.ones(16))
    np.testing.assert_allclose(taper_weights(("tukey", 0.0), 16), np.ones(16))  # a Tukey of 0 is the rectangle
    assert taper_weights("hann", 16, normalise=False).max() == 1.0
    with pytest.raises(ValueError):
        taper_weights("no-such-window", 16)


def test_a_taper_cuts_spectral_leakage():
    n, fs = 128, 32.0
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 5.13 * t)[None, None]  # between two bins: the rectangle leaks power far from 5 Hz
    freqs = np.fft.rfftfreq(n, 1 / fs)
    far = np.abs(freqs - 5.13) > 2

    def leaked(window):
        power = np.abs(np.fft.rfft(taper(x, window), axis=-1)[0, 0]) ** 2
        return power[far].sum() / power.sum()

    assert leaked("hann") < leaked("boxcar") / 50
    windows = np.random.default_rng(0).normal(3.0, 1.0, size=(4, 2, n))
    np.testing.assert_allclose(taper(windows, "hann", demean=True).mean(axis=-1), 0.0, atol=0.3)
    np.testing.assert_allclose(taper(windows, "boxcar"), windows)


def test_taper_step_is_stateless_in_a_pipeline():
    X = np.random.default_rng(0).normal(size=(5, 3, 32))
    step = Taper(("tukey", 0.5))
    np.testing.assert_allclose(step.fit_transform(X), taper(X, ("tukey", 0.5)))
    pipe = make_pipeline(Taper("hann"), StatisticalFeatures())
    assert is_stateless(pipe) and pipe.fit_transform(X).shape[0] == 5
