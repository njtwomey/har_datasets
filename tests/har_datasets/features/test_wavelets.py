from __future__ import annotations

import numpy as np
import pywt

from har_datasets.features import WaveletFeatures


def test_wavelet_relative_energy_sums_to_one(sines):
    w = WaveletFeatures(statistics=["relative_energy"]).fit(sines)
    F = w.transform(sines).reshape(10, 6, -1)
    assert np.allclose(F.sum(axis=2), 1.0, atol=1e-5)


def test_wavelet_statistics_match_pywt(walk):
    stats = ["energy", "relative_energy", "std", "mean_abs", "entropy"]
    ext = WaveletFeatures(statistics=stats).fit(walk)
    out = ext.transform(walk).reshape(-1, len(ext.get_feature_names_out()) // walk.shape[1])
    expected = []
    for x in walk.reshape(-1, walk.shape[2]):
        coeffs = pywt.wavedec(x, "db4", mode="symmetric", level=ext._level())
        energies = [float(np.sum(c**2)) for c in coeffs]
        row = []
        for c, e in zip(coeffs, energies, strict=True):
            p = c**2 / e
            entropy = -(p * np.log(p + 1e-12)).sum() / np.log(len(c))
            row += [np.log1p(e / len(c)), e / sum(energies), c.std(), np.abs(c).mean(), entropy]
        expected.append(row)
    np.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-12)
