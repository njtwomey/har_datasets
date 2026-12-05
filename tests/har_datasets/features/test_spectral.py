from __future__ import annotations

import numpy as np
import pytest

from har_datasets import features as F


def test_spectral_dominant_frequency():
    fs, t = 50.0, np.arange(256) / 50.0
    x = np.sin(2 * np.pi * 5.0 * t)[None, None, :]
    f = F.SpectralFeatures(fs=fs, statistics=["dominant_freq"], n_bands=0).fit(x)
    assert f.transform(x)[0, 0] == pytest.approx(5.0, abs=fs / 256)
