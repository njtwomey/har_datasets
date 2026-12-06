from __future__ import annotations

from dataclasses import replace

import numpy as np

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
