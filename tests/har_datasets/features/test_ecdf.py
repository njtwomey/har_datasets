from __future__ import annotations

import numpy as np

from har_datasets.features import ECDFFeatures


def test_ecdf_matches_numpy_quantiles(walk):
    out = ECDFFeatures(n_components=15).fit(walk).transform(walk).reshape(*walk.shape[:2], -1)
    quantiles = np.quantile(walk, np.linspace(0, 1, 15), axis=2).transpose(1, 2, 0)
    np.testing.assert_allclose(out[..., :15], quantiles, rtol=1e-12)
    np.testing.assert_allclose(out[..., 15], walk.mean(axis=2), rtol=1e-12)
