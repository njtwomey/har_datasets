from __future__ import annotations

import numpy as np

from har_datasets.features import NormFeatures, SensorNormFeatures


def test_norms_match_numpy(walk):
    T = walk.shape[2]
    out = NormFeatures().fit(walk).transform(walk).reshape(*walk.shape[:2], -1)
    np.testing.assert_allclose(out[..., 0], np.abs(walk).mean(axis=2), rtol=1e-12)
    np.testing.assert_allclose(out[..., 1], np.linalg.norm(walk, axis=2) / np.sqrt(T), rtol=1e-12)
    np.testing.assert_allclose(out[..., 2], np.linalg.norm(walk, ord=4, axis=2) / T**0.25, rtol=1e-12)
    np.testing.assert_allclose(out[..., 3], np.abs(walk).max(axis=2), rtol=1e-12)
    np.testing.assert_allclose(out[..., 4], np.log1p((walk**2).mean(axis=2)), rtol=1e-12)


def test_sensor_norms_match_numpy(walk):
    names = ["wrist.acc.x", "wrist.acc.y", "wrist.acc.z"]
    ext = SensorNormFeatures(channel_names=names, orders=(2, "inf")).fit(walk)
    out = ext.transform(walk)
    euclid, largest = np.linalg.norm(walk, axis=1), np.abs(walk).max(axis=1)
    for k, v in enumerate([euclid, largest]):
        block = out[:, 6 * k : 6 * k + 6]
        expected = [v.mean(1), v.std(1), v.min(1), v.max(1), np.median(v, 1), np.ptp(v, 1)]
        np.testing.assert_allclose(block, np.stack(expected, axis=1), rtol=1e-12)
    assert list(ext.get_feature_names_out())[:2] == ["wrist.acc.norm2__mean", "wrist.acc.norm2__std"]
