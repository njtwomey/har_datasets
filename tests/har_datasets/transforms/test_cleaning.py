from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest

import har_datasets as hd
from har_datasets.core.dataset import UNLABELLED
from har_datasets.transforms import clip, drop_unlabelled, interpolate_missing, min_duration, trim


def _with(dataset, i, **changes):
    sessions = list(dataset.sessions)
    sessions[i] = replace(sessions[i], **changes)
    return replace(dataset, sessions=tuple(sessions))


def test_interpolate_fills_short_and_splits_long_gaps(dataset):
    data = dataset.sessions[0].data.copy()
    data[100:103, 0] = np.nan  # short: filled
    data[300 : 300 + int(3 * dataset.fs), 1] = np.inf  # long (3 s): cut out
    out = interpolate_missing(_with(dataset, 0, data=data), max_gap=1.0)
    assert all(np.isfinite(s.data).all() for s in out.sessions)
    assert len(out.sessions) == len(dataset.sessions) + 1
    assert {s.meta.get("part") for s in out.sessions if s.meta.get("part")} == {"0", "1"}


def test_clip_trim_and_min_duration(dataset):
    clipped = clip(dataset, -1.0, 1.0, modalities=["acc"])
    acc = [i for i, c in enumerate(dataset.channels) if c.modality == "acc"]
    assert np.abs(clipped.sessions[0].data[:, acc]).max() <= 1.0
    trimmed = trim(dataset, start=1.0, end=2.0)
    assert len(trimmed.sessions[0]) == len(dataset.sessions[0]) - int(3 * dataset.fs)
    longest = max(len(s) for s in dataset.sessions) / dataset.fs
    assert len(min_duration(dataset, longest).sessions) >= 1
    assert len(min_duration(dataset, longest + 1).sessions) == 0


def test_drop_unlabelled_splits_sessions(dataset):
    baseline = drop_unlabelled(dataset, max_gap=1.0)
    labels = dataset.sessions[0].labels.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, labels != UNLABELLED, False].astype(np.int8)))
    starts, ends = edges[::2], edges[1::2]
    longest = int(np.argmax(ends - starts))
    assert ends[longest] - starts[longest] > 400
    a = (starts[longest] + ends[longest]) // 2 - 100
    labels[a : a + 200] = UNLABELLED  # a 4 s unlabelled hole in the middle of the longest labelled run
    out = drop_unlabelled(_with(dataset, 0, labels=labels), max_gap=1.0)
    assert len(out.sessions) == len(baseline.sessions) + 1
    assert all((s.labels != UNLABELLED).any() for s in out.sessions)
    assert sum(len(s) for s in out.sessions) == sum(len(s) for s in baseline.sessions) - 200


def test_cleaning_cuts_every_task_alike(multitask):
    n = 20 * 50  # samples per segment: walking, sitting, unlabelled (in the lounge), running (no room), sitting
    s = multitask.sessions[0]
    trimmed = trim(multitask, 1.0, 2.0).sessions[0]
    np.testing.assert_array_equal(trimmed.tasks["location"], s.tasks["location"][50:-100])
    pieces = drop_unlabelled(multitask)  # cuts where the activity is unlabelled
    assert len(pieces.sessions) == 2 * len(multitask.sessions)
    np.testing.assert_array_equal(pieces.sessions[1].tasks["location"], s.tasks["location"][3 * n :])
    by_room = drop_unlabelled(multitask.task("location"))  # cuts where the room is unlabelled instead
    np.testing.assert_array_equal(by_room.sessions[1].tasks["activity"], s.labels[4 * n :])
    data = s.data.copy()
    data[300 : 300 + int(3 * multitask.fs), 1] = np.inf  # a long gap: the session is split
    split = interpolate_missing(_with(multitask, 0, data=data), max_gap=1.0)
    first, second = split.sessions[0], split.sessions[1]
    np.testing.assert_array_equal(first.tasks["location"], s.tasks["location"][:300])
    np.testing.assert_array_equal(second.tasks["location"], s.tasks["location"][450:])


def test_interpolate_warns_when_it_drops_a_session_and_its_subject():
    rng = np.random.default_rng(0)
    dead = rng.standard_normal((1000, 3)).astype(np.float32)
    dead[:, 2] = np.nan  # a channel that never recorded: nothing to interpolate from
    sessions = (
        hd.Session(subject="1", data=dead, labels=np.zeros(1000, np.int16)),
        hd.Session(
            subject="2", data=rng.standard_normal((1000, 3)).astype(np.float32), labels=np.zeros(1000, np.int16)
        ),
    )
    ds = hd.HARDataset(name="p", fs=50.0, channels=tuple(hd.imu("wrist", modalities=("acc",))), classes=("a",),
                       sessions=sessions)  # fmt: skip
    with pytest.warns(UserWarning, match=r"dropped 1 session\(s\) of p: session 0 of subject 1 \(20.0 s\): "
                      r"wrist.acc.z has no finite value. Subject\(s\) \['1'\] have no session left"):  # fmt: skip
        out = interpolate_missing(ds)
    assert [s.subject for s in out.sessions] == ["2"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # gaps it can fill or cut out: no warning
        interpolate_missing(replace(ds, sessions=sessions[1:]))


def test_interpolate_fills_binary_gaps_with_the_nearest_sample(binary_ds):
    data = binary_ds.sessions[0].data.copy()
    data[20:30, 3] = np.nan  # the motion sensor switches on at sample 25, in the middle of the gap
    data[100:103, 0] = np.nan
    out = interpolate_missing(_with(binary_ds, 0, data=data)).sessions[0].data
    np.testing.assert_array_equal(out[20:30, 3], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert set(np.unique(out[:, 3]).tolist()) == {0.0, 1.0}
    np.testing.assert_allclose(out[100:103, 0], np.interp([100, 101, 102], [99, 103], data[[99, 103], 0]), rtol=1e-6)
