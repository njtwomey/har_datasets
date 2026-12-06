from __future__ import annotations

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from har_datasets.core.dataset import HARDataset
from har_datasets.transforms import Scale, make_multiscale_windows, make_windows, resample
from har_datasets.transforms.resample import resample_session
from har_datasets.transforms.windowing import _label_windows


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
    w = dataset.window(2.0, 1.0, label="center", keep_unlabelled=True)
    for k in range(len(w)):
        labels = dataset.sessions[w.sessions[k]].labels
        centre = labels[round(w.start[k] * dataset.fs) + 50]  # 2 s windows: sample 50 of 100
        assert w.y[k] == ("" if centre < 0 else dataset.classes[centre])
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

    a = make_multiscale_windows(dataset, 1.0, [2.0], anchor="start")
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
    anchor = make_multiscale_windows(dataset, 1.0, [1, 10], label="anchor", keep_unlabelled=True)
    for k in range(0, len(anchor), 7):
        tick = round(anchor.end[k] * dataset.fs) - 1  # the 1 s window ends at (and includes) its tick
        code = dataset.sessions[anchor.sessions[k]].labels[tick]
        assert anchor.y[k] == ("" if code < 0 else dataset.classes[code])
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


def _labelled(ds: HARDataset, labels: np.ndarray) -> HARDataset:
    n = len(labels)
    session = replace(ds.sessions[0], data=ds.sessions[0].data[:n], labels=labels.astype(np.int16))
    return replace(ds, sessions=(session,))


def test_mode_ties_go_to_the_centre_label(binary_ds):
    # 2 s windows every second (100 samples, step 50): unlabelled | walking, walking | sitting, sitting | walking
    halves = np.repeat([-1, 1, 0, 1], 50)
    ds = _labelled(binary_ds, halves)
    w = make_windows(ds, 2.0, 1.0, keep_unlabelled=True)
    assert w.y.tolist() == ["walking", "sitting", "walking"]  # the label in each window's middle
    np.testing.assert_array_equal(w.purity, 0.5)
    assert make_windows(ds, 2.0, 1.0).y.tolist() == ["walking", "sitting", "walking"]  # none is unlabelled now
    ticks = make_multiscale_windows(ds, 1.0, [2.0], anchor="start", keep_unlabelled=True)
    assert ticks.y.tolist() == w.y.tolist()
    # without a tie the most frequent label wins, wherever the centre is
    clear = _labelled(binary_ds, np.repeat([0, 1, 1, 1], 25))
    assert make_windows(clear, 2.0).y.tolist() == ["walking"]


def test_scale_views_at_their_own_rate_keep_binary_channels_binary(binary_ds):
    w = make_multiscale_windows(binary_ds, 1.0, [1, Scale(size=4, fs=20)])
    view = w.views["4s"].X
    assert set(np.unique(view[:, 3]).tolist()) == {0.0, 1.0}  # the motion sensor
    assert len(np.unique(view[:, 4])) > 2  # the signal strength is filtered, as before
    # each view is cut from the session resampled as resample() does it
    resampled = resample(binary_ds, 20.0).sessions[0].data
    for k in (0, 7, len(w) - 1):
        tick = round(w.end[k] * 50) - 1  # the 1 s window ends at its tick
        last = round(tick / 50 * 20)  # ... and so does the 4 s view, at 20 Hz
        np.testing.assert_array_equal(view[k], resampled[last - 79 : last + 1].T)


def test_multiscale_center_alignment(dataset):
    w = make_multiscale_windows(dataset, 1.0, [1, 4], anchor="center", keep_unlabelled=True)
    # both windows are centred on the tick: the 1 s window is the middle second of the 4 s one
    np.testing.assert_array_equal(w.views["4s"].X[:, :, 75:125], w.X)
    assert w.views["4s"].offset == pytest.approx(-1.5)
    session = dataset.sessions[0].data
    first = np.flatnonzero(w.sessions == 0)
    for k in first[:3]:
        tick = round((w.start[k] + 0.5) * dataset.fs)  # the 1 s window starts half a second before its tick
        np.testing.assert_array_equal(w.X[k], session[tick - 25 : tick + 25].T)
    assert w.start[first[0]] == pytest.approx(1.5)  # the first tick whose 4 s window fits: 2 s


def _label_reference(labels, first, length, n_classes, at):
    """One window at a time: the most common label (unlabelled is -1), ties to the centre's, else the lowest."""
    codes, purity = [], []
    for k, start in enumerate(first.tolist()):
        window = labels[start : start + length]
        counts = [int((window == c).sum()) for c in range(-1, n_classes)]
        if at is None:
            tied = [c - 1 for c, n in enumerate(counts) if n == max(counts)]
            centre = int(window[length // 2])
            code = centre if centre in tied else tied[0]
        else:
            code = int(labels[at[k]])
        codes.append(code)
        purity.append(counts[code + 1] / length)
    return np.array(codes), np.array(purity)


def test_window_labels_match_a_window_by_window_reference():
    rng = np.random.default_rng(0)
    labels = np.repeat(rng.integers(-1, 3, 60), rng.integers(1, 9, 60)).astype(np.int16)  # short runs: many ties
    for length in (4, 7, 16):
        first = np.arange(0, len(labels) - length, 3)
        for at in (None, first + length // 2):
            codes, purity = _label_windows(labels, first, length, 3, at)
            expected_codes, expected_purity = _label_reference(labels, first, length, 3, at)
            np.testing.assert_array_equal(codes, expected_codes)
            np.testing.assert_array_equal(purity, expected_purity)


def test_multiscale_windows_match_a_tick_by_tick_reference(dataset):
    scales = [1, 3, Scale(size=4, fs=10)]
    w = make_multiscale_windows(dataset, 0.5, scales, anchor="end", label="anchor", keep_unlabelled=True)
    rows = 0
    for i, s in enumerate(dataset.sessions):  # cut every scale's window at every tick, one at a time
        at_rate = {f: resample_session(s.data, dataset.fs, f)[0] for f in (dataset.fs, 10.0)}
        expected = {"1s": [], "3s": [], "4s": []}
        for tick in np.arange(0, (len(s) - 1) / dataset.fs + 1e-9, 0.5):
            cut = {}
            for name, size, f in (("1s", 1, dataset.fs), ("3s", 3, dataset.fs), ("4s", 4, 10.0)):
                end, length = round(tick * f), round(size * f)
                if end - length + 1 >= 0 and end + 1 <= len(at_rate[f]):
                    cut[name] = at_rate[f][end - length + 1 : end + 1].T
            if len(cut) == 3:
                for name, x in cut.items():
                    expected[name].append(x)
        n = len(expected["1s"])
        np.testing.assert_array_equal(w.X[rows : rows + n], np.array(expected["1s"], dtype=np.float32))
        for name in ("3s", "4s"):
            np.testing.assert_array_equal(w.views[name].X[rows : rows + n], np.array(expected[name], dtype=np.float32))
        assert (w.sessions[rows : rows + n] == i).all()
        rows += n
    assert rows == len(w)


def test_multiscale_windows_are_written_into_their_arrays(dataset):
    tracemalloc.start()
    w = make_multiscale_windows(dataset, 0.5, [1, 4, Scale(size=8, fs=10)], keep_unlabelled=True)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    result = w.X.nbytes + sum(v.X.nbytes for v in w.views.values())
    assert peak < 1.5 * result  # the windows and one session's copies, not a second copy of every window
