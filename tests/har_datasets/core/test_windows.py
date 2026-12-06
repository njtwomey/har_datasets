from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

import har_datasets as hd
from har_datasets.core import vocabulary as voc
from har_datasets.core.info import ChannelSpec, imu
from har_datasets.core.windows import View, Windows, concat_windows

CH = tuple(imu("wrist", modalities=("acc",)))


def _w(n: int = 3, **kw) -> Windows:
    args = {
        "X": np.zeros((n, 3, 10), np.float32), "y": np.array(["a"] * n), "subjects": np.array(["s1"] * n),
        "sessions": np.zeros(n, np.int32), "start": np.arange(n, dtype=float), "purity": np.ones(n), "fs": 10.0,
        "channels": CH, "classes": ("a",), "dataset": "d",
    }  # fmt: skip
    return Windows(**{**args, **kw})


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


def test_invariants_are_enforced():
    _w()
    with pytest.raises(ValueError, match="y has shape"):
        _w(y=np.array(["a", "b"]))
    with pytest.raises(ValueError, match="subjects has shape"):
        _w(subjects=np.array(["1"]))
    with pytest.raises(ValueError, match="3 channels, but 1 channel specs"):
        _w(channels=CH[:1])
    with pytest.raises(ValueError, match="Duplicate channels"):
        _w(X=np.zeros((3, 6, 10), np.float32), channels=CH + CH)
    with pytest.raises(ValueError, match="Duplicate classes"):
        _w(classes=("a", "a"))
    with pytest.raises(ValueError, match="must be positive"):
        _w(fs=0.0)
    with pytest.raises(ValueError, match="n_windows, n_channels, n_timesteps"):
        _w(X=np.zeros((3, 30), np.float32))
    with pytest.raises(ValueError, match="View '5s' has shape"):
        _w(views={"5s": View(X=np.zeros((2, 3, 50), np.float32), fs=10.0)})
    from har_datasets.core.windows import Track

    with pytest.raises(ValueError, match="Task 'location' has 2 labels"):
        _w(tasks={"location": Track(y=np.array(["x", "y"]), purity=np.ones(2), classes=("x", "y"))})
    w = _w(X=np.zeros((3, 3, 10)), y=["a", "a", "a"], sessions=[0, 0, 1])  # converted to the documented types
    assert w.X.dtype == np.float32 and w.y.dtype.kind == "U" and w.sessions.dtype == np.int32


def test_arrays_are_read_only(windows):
    for a in (windows.X, windows.y, windows.subjects, windows.sessions, windows.start, windows.purity):
        assert not a.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        windows.X[0] = 0
    sub = windows[np.arange(4)]
    assert not sub.X.flags.writeable


def test_splits_survive_a_round_trip(tmp_path):
    w = _w(splits={"empty": (), "comma": ("a,b", "c")}, subjects=np.array(["a,b", "a,b", "c"]))
    back = Windows.load(w.save(tmp_path / "w.npz"))
    assert dict(back.splits) == {"empty": (), "comma": ("a,b", "c")}


def test_windows_with_comma_joined_splits_still_load(tmp_path):
    path = _w(splits={"default": ("s1",)}).save(tmp_path / "w.npz")
    with np.load(path) as z:
        old = {k: z[k] for k in z.files if k not in ("splits", "vocabulary")}
    np.savez(tmp_path / "old.npz", **old, split_names=np.array(["default", "none"]), split_values=np.array(["s1", ""]))
    assert dict(Windows.load(tmp_path / "old.npz").splits) == {"default": ("s1",), "none": ()}


def test_concat_windows_checks_scales_handles_empty_parts_and_keeps_splits():
    a = _w(2, views={"5s": View(X=np.zeros((2, 3, 50), np.float32), fs=10.0, offset=-4.0)})
    b = _w(6, views={"5s": View(X=np.zeros((6, 3, 50), np.float32), fs=10.0, offset=0.0)})
    with pytest.raises(ValueError, match=r"offset -4\.0 vs 0\.0"):  # was silently averaged
        concat_windows([a, b], "x")
    slower = _w(2, views={"5s": View(X=np.zeros((2, 3, 25), np.float32), fs=5.0, offset=-4.0)})
    with pytest.raises(ValueError, match=r"fs 10\.0 vs 5\.0"):
        concat_windows([a, slower], "x")
    empty = _w(0, views={"5s": View(X=np.zeros((0, 3, 50), np.float32), fs=10.0, offset=-4.0)})
    both = concat_windows([empty, a, empty], "x")
    assert len(both) == 2 and both.views["5s"].offset == -4.0
    assert len(concat_windows([empty, empty], "x")) == 0
    s = concat_windows([_w(2, splits={"default": ("s1",)}), _w(2, splits={"default": ("s1",), "b": ("s2",)})], "x")
    assert dict(s.splits) == {"default": ("s1",), "b": ("s2",)}


def test_subsets_and_views_keep_the_recipe_without_a_fingerprint(multitask):
    from har_datasets.transforms import make_multiscale_windows

    w = multitask.window(2.0, 1.0, keep_unlabelled=True).with_fingerprint(None, '{"source": "x"}')
    assert w.fingerprint is None
    assert w.labelled().recipe == w.recipe
    assert w.task("location").recipe == w.recipe
    assert w.task("location", labelled=False).recipe == w.recipe
    m = make_multiscale_windows(multitask, 1.0, [1, 4]).with_fingerprint(None, '{"source": "y"}')
    assert m.view("4s").recipe == m.recipe and m.view("1s").recipe == m.recipe


def test_switching_tasks_back_keeps_rows_only_without_dropping(multitask):
    w = multitask.window(2.0, 1.0)
    assert len(w.task("location").task("activity")) < len(w)  # the windows without a room are gone
    back = w.task("location", labelled=False).task("activity")
    assert len(back) == len(w)
    np.testing.assert_array_equal(back.y, w.y)


@pytest.fixture
def scratch_vocabulary(monkeypatch):
    monkeypatch.setattr(voc, "_REGISTERED", dict(voc._REGISTERED))
    monkeypatch.setattr(voc, "_REGISTERED_SITES", dict(voc._REGISTERED_SITES))
    return monkeypatch


def _forget(monkeypatch) -> None:
    monkeypatch.setattr(voc, "_REGISTERED", {})
    monkeypatch.setattr(voc, "_REGISTERED_SITES", {})
    monkeypatch.setattr(voc, "_import_catalogue", lambda: False)


def test_windows_carry_their_custom_vocabulary(scratch_vocabulary, tmp_path):
    hd.register_modality("door", "1", kind="binary")
    hd.register_site("porch")
    channels = (ChannelSpec(placement="porch", modality="door", axis="value", unit="1"),)
    w = _w(X=np.zeros((3, 1, 10), np.float32), channels=channels)
    path = w.save(tmp_path / "w.npz")
    with np.load(path) as z:
        assert json.loads(str(z["vocabulary"]))["modalities"][0]["kind"] == "binary"
    blob = pickle.dumps(w)
    _forget(scratch_vocabulary)
    assert Windows.load(path).channels[0].kind == "binary"
    _forget(scratch_vocabulary)
    assert pickle.loads(blob).channels[0].kind == "binary" and "porch" in voc._REGISTERED_SITES
