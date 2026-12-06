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


def test_task_selects_what_to_learn(multitask, tmp_path):
    from har_datasets.core.windows import Windows

    w = multitask.window(2.0, 1.0).with_fingerprint("fp", '{"source": "x"}')
    assert w.target == "activity" and w.task_names == ("activity", "location")
    assert (w.y != "").all() and (w.tasks["location"].y == "").any()  # running is labelled, its room is not
    loc = w.task("location")
    assert loc.target == "location" and (loc.y != "").all() and len(loc) < len(w)
    assert loc.classes == ("hall", "kitchen", "lounge") and set(loc.tasks) == {"activity"}
    assert loc.fingerprint not in (None, "fp") and loc.recipe == w.recipe
    assert "target='location'" in repr(loc)
    every = w.task("location", labelled=False)
    assert len(every) == len(w) and every.fingerprint not in (None, "fp", loc.fingerprint)
    np.testing.assert_array_equal(every.y, w.tasks["location"].y)
    np.testing.assert_array_equal(every.purity, w.tasks["location"].purity)
    np.testing.assert_array_equal(every.tasks["activity"].y, w.y)
    np.testing.assert_array_equal(every.task("activity", labelled=False).y, w.y)
    assert w.task("activity") is w
    sub = loc[np.arange(3)]
    assert sub.target == "location" and len(sub.tasks["activity"].y) == 3
    with pytest.raises(KeyError, match="No task"):
        w.task("room")
    back = Windows.load(loc.save(tmp_path / "loc.npz"))
    assert back.target == "location" and back.fingerprint == loc.fingerprint and back.classes == loc.classes
    t, u = back.tasks["activity"], loc.tasks["activity"]
    np.testing.assert_array_equal(t.y, u.y)
    np.testing.assert_array_equal(t.purity, u.purity)
    assert t.classes == u.classes


def test_windows_saved_before_tasks_still_load(windows, tmp_path):
    from har_datasets.core.windows import Windows

    path = windows.save(tmp_path / "w.npz")
    with np.load(path) as z:
        old = {k: z[k] for k in z.files if k != "target" and not k.startswith("task")}
    np.savez(tmp_path / "old.npz", **old)
    w = Windows.load(tmp_path / "old.npz")
    assert w.target == "activity" and w.tasks == {}
    np.testing.assert_array_equal(w.y, windows.y)


def test_concat_windows_keeps_every_task(windows, multitask):
    from har_datasets.core.windows import concat_windows

    w = multitask.window(2.0, 1.0)
    both = concat_windows([windows, w], "both")
    assert set(both.tasks) == {"location"} and len(both.tasks["location"].y) == len(both)
    assert (both.tasks["location"].y[: len(windows)] == "").all()
    assert both.tasks["location"].classes == ("hall", "kitchen", "lounge")
    assert len(both.task("location")) == len(w.task("location"))
    with pytest.raises(ValueError, match="tasks"):
        concat_windows([w, w.task("location")], "x")
