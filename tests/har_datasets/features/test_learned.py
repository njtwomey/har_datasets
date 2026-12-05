from __future__ import annotations

import numpy as np
import pytest

from har_datasets.features import SparseCodingFeatures


def test_sparse_coding_shapes_names_and_determinism(windows):
    sc = SparseCodingFeatures(n_atoms=6, patch=0.2, stride=0.1, fs=windows.fs, max_patches=500, max_iter=2)
    F = sc.fit(windows.X).transform(windows.X[:7])
    assert F.shape == (7, 12)
    assert (F >= 0).all()
    assert list(sc.get_feature_names_out())[:2] == ["atom00__pos", "atom01__pos"]
    assert sc.atoms_.shape == (6, windows.X.shape[1], 10)
    assert sc.codes(windows.X[:2]).shape[::2] == (2, 6)
    assert sc.reconstruct(windows.X[:3]).shape == windows.X[:3].shape
    assert sc._starts(100)[-1] == 90 and sc._starts(20).tolist() == [0, 5, 10]
    again = SparseCodingFeatures(n_atoms=6, patch=0.2, stride=0.1, fs=windows.fs, max_patches=500, max_iter=2)
    np.testing.assert_allclose(again.fit(windows.X).transform(windows.X[:7]), F)


def test_sparse_coding_rejects_short_windows():
    with pytest.raises(ValueError, match="shorter"):
        SparseCodingFeatures(patch=1.0, fs=50).fit(np.zeros((4, 3, 20)))
