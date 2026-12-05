from __future__ import annotations

import numpy as np

from har_datasets.features import (
    WaveletFeatures,
)


def test_wavelet_relative_energy_sums_to_one(sines):
    w = WaveletFeatures(statistics=["relative_energy"]).fit(sines)
    F = w.transform(sines).reshape(10, 6, -1)
    assert np.allclose(F.sum(axis=2), 1.0, atol=1e-5)
