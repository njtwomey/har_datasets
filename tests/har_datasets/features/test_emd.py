from __future__ import annotations

import itertools
import subprocess
import sys

import numpy as np
import pytest

from har_datasets.features import EMDFeatures


def test_importing_the_package_does_not_load_pyemd():
    code = "import sys, har_datasets, har_datasets.features; print('PyEMD' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_emd_features_of_a_two_tone_signal():
    t = np.arange(256) / 50.0
    x = (np.sin(2 * np.pi * 8.0 * t) + 2.0 * np.sin(2 * np.pi * 1.0 * t))[None, None, :]
    ext = EMDFeatures(fs=50.0, n_imfs=2).fit(x)
    out = dict(zip(ext._statistic_names(), ext.transform(x)[0], strict=True))
    assert out["imf1_mean_frequency"] == pytest.approx(8.0, rel=0.1)  # the fast tone first
    assert out["imf2_mean_frequency"] == pytest.approx(1.0, rel=0.25)
    assert out["imf2_energy_ratio"] > out["imf1_energy_ratio"]  # the slow tone has four times the power
    with pytest.raises(TypeError, match="fs"):
        EMDFeatures()


def _emd_reference(x, fs, n_imfs, max_iterations):
    """PyEMD on one window at a time: the statistics of its first IMFs."""
    from PyEMD import EMD

    out = np.zeros((n_imfs, 3))
    if x.std() < 1e-8:
        return out
    imfs = EMD(MAX_ITERATION=max_iterations)(x - x.mean(), max_imf=n_imfs)[:n_imfs]
    total = (imfs**2).sum()
    for k, imf in enumerate(imfs):
        crossings = sum(1 for a, b in itertools.pairwise(imf) if (a < 0) != (b < 0))
        out[k] = (imf @ imf / total, crossings * fs / (2 * len(imf)), imf.std())
    return out


def test_emd_features_match_pyemd_window_by_window(walk):
    x = walk[:6]
    x[0, 0] = 1.0  # a flat channel: zeros
    # one row per window and channel; columns imf1_energy_ratio, imf1_mean_frequency, imf1_std, imf2_...
    expected = np.array([_emd_reference(row, 50.0, 2, 100).ravel() for row in x.reshape(-1, x.shape[2])])
    for n_jobs in (1, 2):
        out = EMDFeatures(fs=50.0, n_imfs=2, max_iterations=100, n_jobs=n_jobs).fit(x).transform(x)
        np.testing.assert_allclose(out.reshape(len(expected), -1), expected, rtol=1e-12, atol=1e-12)
