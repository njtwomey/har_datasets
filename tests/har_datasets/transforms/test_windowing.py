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


def test_multiscale_end_aligned(dataset):
    from har_datasets.transforms import Scale, make_multiscale_windows

    w = make_multiscale_windows(dataset, 1.0, [1, 4, Scale(size=8, fs=10)])
    assert w.scale == "1s"
    assert w.scales == ("1s", "4s", "8s")
    assert w.X.shape[1:] == (9, 50)
    assert w.views["4s"].X.shape == (len(w), 9, 200)
    assert w.views["8s"].X.shape == (len(w), 9, 80)
    assert w.views["8s"].fs == 10
    # every scale ends at the tick: the 1 s window is the last second of the 4 s one
    np.testing.assert_array_equal(w.views["4s"].X[:, :, -50:], w.X)
    assert w.views["4s"].offset == pytest.approx(-3.0)
    # no tick before the longest window fits
    assert (w.start + w.views["8s"].offset >= -1e-9).all()


def test_multiscale_matches_fixed_windows(dataset):
    from har_datasets.transforms import make_multiscale_windows

    a = make_multiscale_windows(dataset, 1.0, [2.0], align="start")
    b = dataset.window(2.0, 1.0)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_allclose(a.start, b.start)
    assert not a.views


def test_multiscale_pad_and_labels(dataset):
    from har_datasets.transforms import make_multiscale_windows

    dropped = make_multiscale_windows(dataset, 1.0, [1, 10])
    padded = make_multiscale_windows(dataset, 1.0, [1, 10], pad=True)
    assert len(padded) > len(dropped)
    first = padded[np.flatnonzero(padded.sessions == 0)[:1]]
    # the first tick's 10 s window overhangs the session start: edge values repeat
    long = first.views["10s"].X[0]
    np.testing.assert_array_equal(long[:, 0], long[:, 1])
    by_long = make_multiscale_windows(dataset, 1.0, [1, 10], label_scale="10s")
    assert by_long.scale == "10s"
    assert by_long.views["1s"].offset == pytest.approx(9.0)
    anchor = make_multiscale_windows(dataset, 1.0, [1, 10], label="anchor")
    assert len(anchor) > 0
    with pytest.raises(ValueError, match="label_scale"):
        make_multiscale_windows(dataset, 1.0, [1, 10], label_scale="3s")
    with pytest.raises(ValueError, match="distinct"):
        make_multiscale_windows(dataset, 1.0, [1, 1.0])


@pytest.mark.parametrize("label", ["mode", "center"])
def test_windows_label_every_task_by_the_same_rule(multitask, label):
    w = multitask.window(2.0, 1.0, label=label, keep_unlabelled=True)
    direct = multitask.task("location").window(2.0, 1.0, label=label, keep_unlabelled=True)
    np.testing.assert_array_equal(w.tasks["location"].y, direct.y)
    np.testing.assert_allclose(w.tasks["location"].purity, direct.purity)
    np.testing.assert_array_equal(direct.tasks["activity"].y, w.y)
    assert w.tasks["location"].classes == ("hall", "kitchen", "lounge")


def test_the_target_decides_which_windows_are_kept(multitask):
    by_activity = multitask.window(2.0, 1.0)
    assert (by_activity.y != "").all() and (by_activity.tasks["location"].y == "").any()  # running: no room
    by_room = multitask.task("location").window(2.0, 1.0)
    assert (by_room.y != "").all() and (by_room.tasks["activity"].y == "").any()  # a room, no activity
    pure = multitask.task("location").window(2.0, 1.0, min_purity=1.0)  # windows in the lounge span two activities
    assert (pure.purity == 1.0).all() and (pure.tasks["activity"].purity < 1.0).any()


def test_multiscale_windows_label_every_task(multitask):
    from har_datasets.transforms import make_multiscale_windows

    w = make_multiscale_windows(multitask, 1.0, [1, 4], keep_unlabelled=True)
    direct = make_multiscale_windows(multitask.task("location"), 1.0, [1, 4], keep_unlabelled=True)
    np.testing.assert_array_equal(w.tasks["location"].y, direct.y)
    np.testing.assert_allclose(w.tasks["location"].purity, direct.purity)
    long = w.view("4s").task("location")
    assert long.scale == "4s" and (long.y != "").all() and long.X.shape[2] == 200
    kept = make_multiscale_windows(multitask, 1.0, [1, 4], label="anchor")
    assert (kept.y != "").all() and len(kept.tasks["location"].y) == len(kept)
