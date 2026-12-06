"""The SPHERE challenge builder on a tiny recording in the published format (no network)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.catalogue import sphere_challenge as sc

VIDEO_COLUMNS = ["t", *sc.VIDEO_FEATURES]


@pytest.fixture
def raw(tmp_path):
    """One sequence of 20 s: an accelerometer gap at 8-10 s, the kitchen AP heard until 5 s, the kitchen PIR firing at
    2-4 s, a person in the kitchen camera's view at 1-3 s, two annotators who disagree at 5-6 s."""
    seq = tmp_path / "extracted" / "train" / "00001"
    seq.mkdir(parents=True)
    (seq / "meta.json").write_text(json.dumps({"annotators": [3, 7], "start": 0, "end": 20.0}))
    t = np.arange(0.01, 20.0, 0.05)
    t = t[(t < 8.0) | (t > 10.0)]
    acc = pd.DataFrame({"t": t, "x": 1.0, "y": 0.0, "z": -0.5})
    acc["Kitchen_AP"] = np.where(t < 5.0, -60.0, np.nan)
    acc["Lounge_AP"] = -80.0
    acc["Upstairs_AP"] = np.nan
    acc["Study_AP"] = np.nan
    acc.to_csv(seq / "acceleration.csv", index=False)
    pd.DataFrame({"start": [2.0], "end": [4.0], "name": ["kitchen"], "index": [4]}).to_csv(seq / "pir.csv", index=False)
    tv = np.arange(1.0, 3.0, 0.031)
    video = pd.DataFrame(dict.fromkeys(sc.VIDEO_FEATURES, 100.0), index=range(len(tv)))
    video.insert(0, "t", tv)
    video.to_csv(seq / "video_kitchen.csv", index=False)
    for camera in ("hallway", "living_room"):
        pd.DataFrame(columns=VIDEO_COLUMNS).to_csv(seq / f"video_{camera}.csv", index=False)
    annotations = [[(0.0, 6.0, "a_walk"), (6.0, 20.0, "p_sit")], [(0.0, 5.0, "a_walk"), (5.0, 20.0, "p_sit")]]
    for k, rows in enumerate(annotations):
        pd.DataFrame(rows, columns=["start", "end", "name"]).assign(index=0).to_csv(seq / f"annotations_{k}.csv")
        pd.DataFrame([(0.0, 20.0, "kitchen")], columns=["start", "end", "name"]).to_csv(seq / f"location_{k}.csv")
    return tmp_path / "extracted"


def channel(ds, session, name):
    return ds.sessions[session].data[:, ds.channel_names.index(name)]


def times(ds, session):
    return float(ds.sessions[session].meta["start"]) + np.arange(len(ds.sessions[session])) / ds.fs


def test_build_puts_every_stream_on_the_grid(raw, home):
    ds = sc.SphereChallenge(home=home).build(root=raw, strict=False)
    assert ds.fs == 20.0 and len(ds.channels) == 64 and ds.subjects == ["1"]
    # the accelerometer gap (8-10 s) splits the recording
    assert [s.meta["part"] for s in ds.sessions] == ["0", "1"]
    assert ds.sessions[0].meta == {"sequence": "00001", "part": "0", "start": "0.05", "annotators": "2"}
    t = times(ds, 0)
    assert t[-1] < 8.0 and times(ds, 1)[0] > 10.0
    np.testing.assert_allclose(channel(ds, 0, "wrist_dominant.acc.x"), GRAVITY, rtol=1e-6)
    # RSSI: interpolated where packets arrive, the floor elsewhere (and throughout for an access point never heard)
    rssi = channel(ds, 0, "kitchen_ap.rssi.value")
    assert np.all(rssi[t < 4.9] == -60.0) and np.all(rssi[t > 5.1] == sc.RSSI_FLOOR)
    assert np.all(channel(ds, 0, "upstairs_ap.rssi.value") == sc.RSSI_FLOOR)
    assert np.all(channel(ds, 1, "lounge_ap.rssi.value") == -80.0)
    # PIR: 1 inside the [start, end) activation interval, like the annotations: the grid point at 4.0 s is off
    pir = channel(ds, 0, "kitchen.pir.value")
    assert set(np.unique(pir)) == {0.0, 1.0}
    grid = np.round(t * ds.fs)  # whole grid steps, free of rounding
    np.testing.assert_array_equal(pir == 1.0, (grid >= 2.0 * ds.fs) & (grid < 4.0 * ds.fs))
    assert 4.0 * ds.fs in grid
    assert not channel(ds, 0, "hall.pir.value").any()
    # video: in view (and the features) only while detections are at most 1 s apart
    in_view = channel(ds, 0, "kitchen.video_in_view.value") == 1.0
    np.testing.assert_array_equal(in_view, (t >= 1.0) & (t <= tv_last(raw)))
    assert np.all(channel(ds, 0, "kitchen.video_3d.centre_z")[in_view] == 100.0)
    assert np.all(channel(ds, 0, "kitchen.video_2d.tl_x")[~in_view] == 0.0)
    assert not channel(ds, 0, "hall.video_in_view.value").any()


def tv_last(raw):
    return float(pd.read_csv(raw / "train" / "00001" / "video_kitchen.csv")["t"].iloc[-1])


def test_labels_need_a_majority_of_the_annotators(raw, home):
    ds = sc.SphereChallenge(home=home).build(root=raw, strict=False)
    t, labels = times(ds, 0), ds.sessions[0].labels
    walking, sitting = ds.classes.index("walking"), ds.classes.index("sitting")
    assert np.all(labels[t < 5.0] == walking)
    assert np.all(labels[(t >= 5.0) & (t < 6.0)] == -1)  # the two annotators disagree
    assert np.all(labels[t >= 6.0] == sitting)
    assert np.all(ds.sessions[1].labels == sitting)
    # the room is a second task, labelled by the same rule
    assert ds.tasks["location"] == tuple(sc.ROOMS)
    rooms = ds.task("location")
    assert all(np.all(s.labels == rooms.classes.index("kitchen")) for s in rooms.sessions)


def test_majority():
    one = pd.DataFrame({"start": [0.0, 2.0], "end": [2.0, 4.0], "name": ["a", "b"]})
    other = pd.DataFrame({"start": [0.0], "end": [3.0], "name": ["a"]})
    t = np.array([0.5, 2.5, 3.5, 5.0])
    assert sc.majority([one], t, ["a", "b"]).tolist() == ["a", "b", "b", "none"]
    assert sc.majority([one, other], t, ["a", "b"]).tolist() == ["a", "none", "none", "none"]
    with pytest.raises(KeyError, match="unknown annotation"):
        sc.majority([one], t, ["a"])


def test_majority_counts_every_interval_of_an_annotator():
    # a nested interval: the enclosing label holds again once the nested one ends
    nested = pd.DataFrame({"start": [0.0, 3.0], "end": [10.0, 4.0], "name": ["a_walk", "t_turn"]})
    t = np.array([1.0, 3.5, 5.0, 9.0, 10.0])
    names = ["a_walk", "t_turn"]
    assert sc.majority([nested], t, names).tolist() == ["a_walk", "t_turn", "a_walk", "a_walk", "none"]
    # so a second annotator who agrees keeps those times labelled
    agree = pd.DataFrame({"start": [0.0], "end": [10.0], "name": ["a_walk"]})
    assert sc.majority([nested, agree], t, names).tolist() == ["a_walk", "none", "a_walk", "a_walk", "none"]
    # overlapping intervals: the later one gives the name of the time they share; times need not be sorted
    overlap = pd.DataFrame({"start": [4.0, 0.0], "end": [8.0, 6.0], "name": ["t_turn", "a_walk"]})
    assert sc.majority([overlap], np.array([7.0, 1.0, 5.0]), names).tolist() == ["t_turn", "a_walk", "t_turn"]


def test_pir_columns_are_read_by_name(raw, home):
    seq = raw / "train" / "00001"
    pd.read_csv(seq / "pir.csv")[["index", "name", "end", "start"]].to_csv(seq / "pir.csv", index=False)
    ds = sc.SphereChallenge(home=home).build(root=raw, strict=False)
    t = times(ds, 0)
    np.testing.assert_array_equal(channel(ds, 0, "kitchen.pir.value") == 1.0, (t > 1.99) & (t < 3.99))


def test_interpolate_marks_long_gaps_invalid():
    t = np.array([0.0, 0.5, 3.0, 3.5])
    values, valid = sc.interpolate(t, t[:, None] * 2, np.array([0.25, 1.0, 3.25, 4.0]), max_gap=1.0)
    assert valid.tolist() == [True, False, True, False]
    np.testing.assert_allclose(values[valid, 0], [0.5, 6.5])
