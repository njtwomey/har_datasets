from __future__ import annotations

import numpy as np
import pytest


def test_window_shapes(dataset, windows):
    assert windows.X.shape[1:] == (9, 100)
    assert windows.X.dtype == np.float32
    assert len(windows.y) == len(windows) == len(windows.subjects)
    assert set(windows.y) == {"walking", "sitting", "running"}
    assert windows.X.flags["C_CONTIGUOUS"]


def test_window_purity_and_unlabelled(dataset):
    all_w = dataset.window(2.0, 1.0, keep_unlabelled=True)
    assert "" in set(all_w.y)
    pure = dataset.window(2.0, 1.0, min_purity=1.0)
    assert (pure.purity == 1.0).all()
    assert len(pure) < len(dataset.window(2.0, 1.0))


def test_window_content_matches_session(dataset):
    w = dataset.window(2.0, 2.0, keep_unlabelled=True)
    first = w.X[w.sessions == 0]
    np.testing.assert_array_equal(first[1], dataset.sessions[0].data[100:200].T)
    assert w.start[1] == pytest.approx(2.0)


def test_window_center_label(dataset):
    w = dataset.window(2.0, 1.0, label="center")
    assert len(w) > 0
    with pytest.raises(ValueError):
        dataset.window(2.0, label="first")
