from __future__ import annotations

import numpy as np
import pytest


def test_subset(windows):
    sub = windows[windows.y == "walking"]
    assert set(sub.y) == {"walking"}
    assert sub.channels == windows.channels


def test_multiscale_view_subset_and_roundtrip(dataset, tmp_path):
    from har_datasets.core.windows import Windows
    from har_datasets.transforms import make_multiscale_windows

    w = make_multiscale_windows(dataset, 1.0, [1, 4]).with_fingerprint("abc")
    long = w.view("4s")
    assert long.X.shape[2] == 200 and not long.views and long.scale == "4s"
    assert long.fingerprint not in (None, "abc")
    np.testing.assert_allclose(long.start, w.start - 3.0)
    assert w.view("1s").fingerprint != long.fingerprint
    sub = w[np.arange(5)]
    assert sub.views["4s"].X.shape[0] == 5
    loaded = Windows.load(w.save(tmp_path / "w.npz"))
    assert loaded.scales == w.scales and loaded.fingerprint == "abc"
    np.testing.assert_array_equal(loaded.views["4s"].X, w.views["4s"].X)
    assert loaded.views["4s"].offset == w.views["4s"].offset
    with pytest.raises(KeyError):
        w.view("9s")


def test_labelled_end_and_concat(dataset):
    from har_datasets.core.windows import concat_windows

    w = dataset.window(2.0, 1.0, keep_unlabelled=True).with_fingerprint("fp", '{"source": "x"}')
    assert (w.y == "").any()
    lab = w.labelled()
    assert (lab.y != "").all() and lab.fingerprint not in {None, "fp"} and lab.recipe == w.recipe
    np.testing.assert_allclose(w.end - w.start, 2.0)
    both = concat_windows([lab, lab], "two")
    assert len(both) == 2 * len(lab) and both.dataset == "two" and both.fingerprint is None
    assert len(np.unique(both.sequences[:, 0])) == 2 * len(np.unique(lab.sequences[:, 0]))
