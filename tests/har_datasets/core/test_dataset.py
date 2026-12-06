from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import har_datasets as hd
from har_datasets.core import dataset as dataset_module
from har_datasets.core import vocabulary as voc
from har_datasets.core.dataset import HARDataset, Session, concat
from har_datasets.core.info import ChannelSpec, imu


def test_build_and_cache_roundtrip(dataset, home):
    assert dataset.fs == 50
    assert len(dataset.sessions) == 8
    assert dataset.subjects == ["0", "1", "2", "3"]
    assert dataset.classes == ("running", "sitting", "walking")
    again = hd.load("synthetic", home=home)
    assert again.channel_names == dataset.channel_names
    assert again.sessions[3].meta == {"trial": "1"}
    for a, b in zip(again.sessions, dataset.sessions, strict=True):
        np.testing.assert_array_equal(a.data, b.data)
        np.testing.assert_array_equal(a.labels, b.labels)


def test_unlabelled_samples(dataset):
    durations = dataset.class_durations()
    assert durations["<unlabelled>"] == pytest.approx(8 * 20)
    assert durations["sitting"] == pytest.approx(8 * 40)


def test_select(dataset):
    acc = dataset.select(modalities="acc")
    assert all(c.modality == "acc" for c in acc.channels)
    assert len(acc.channels) == 6
    wrist = dataset.select(sites=["wrist"])
    assert {c.placement for c in wrist.channels} == {"wrist_right"}
    named = dataset.select(["chest.acc.z", "wrist_right.gyro.x"])
    assert named.channel_names == ("chest.acc.z", "wrist_right.gyro.x")
    i, j = dataset.channel_names.index("chest.acc.z"), dataset.channel_names.index("wrist_right.gyro.x")
    np.testing.assert_array_equal(named.sessions[0].data, dataset.sessions[0].data[:, [i, j]])
    assert named.sessions[0].data.flags.c_contiguous
    with pytest.warns(UserWarning, match="ankle"), pytest.raises(ValueError, match="matched no channels"):
        dataset.select(sites="ankle")
    with pytest.raises(KeyError):
        dataset.select(["nope.acc.x"])


def test_select_checks_the_names_it_is_given(dataset):
    with pytest.raises(ValueError, match="unknown modalities"):  # a typo
        dataset.select(modalities=["acc", "gyroo"])
    with pytest.raises(ValueError, match="unknown sites"):
        dataset.select(sites=["wirst"])
    with pytest.warns(UserWarning, match=r"\['mag'\] not in this dataset"):  # known, but this dataset has none
        both = dataset.select(modalities=["acc", "mag"])
    assert {c.modality for c in both.channels} == {"acc"}
    with pytest.raises(ValueError, match="Duplicate channels"):
        dataset.select(["chest.acc.x", "chest.acc.x"])


def test_select_everything_is_the_dataset_itself(dataset):
    assert dataset.select() is dataset
    assert dataset.select(modalities=["acc", "gyro"]) is dataset
    assert dataset.select(list(dataset.channel_names)) is dataset
    reordered = dataset.select(list(reversed(dataset.channel_names)))
    assert reordered is not dataset and reordered.channel_names == tuple(reversed(dataset.channel_names))


def test_filter_and_relabel(dataset):
    sub = dataset.filter(subjects=["1"], where={"trial": "0"})
    assert len(sub.sessions) == 1
    only = dataset.filter(classes=["walking"])
    assert only.classes == ("walking",)
    coarse = dataset.relabel("coarse")
    assert set(coarse.classes) == {"walking", "sitting", "running"}
    merged = dataset.relabel({"running": "walking"})
    assert merged.classes == ("sitting", "walking")
    assert merged.class_durations()["walking"] == pytest.approx(8 * 40)
    dropped = dataset.relabel({"sitting": None})
    assert "sitting" not in dropped.classes


def test_resample(dataset):
    ds = dataset.resample(25)
    assert ds.fs == 25
    assert len(ds.sessions[0]) == len(dataset.sessions[0]) // 2
    np.testing.assert_allclose(ds.class_durations(), dataset.class_durations(), rtol=0.01)
    assert dataset.resample(50) is dataset
    up = dataset.resample(100)
    assert len(up.sessions[0]) == 2 * len(dataset.sessions[0])


def test_to_frame(dataset):
    df = dataset.to_frame()
    assert len(df) == dataset.n_samples
    assert {"subject", "session", "time", "activity", "trial"} <= set(df.columns)
    assert df["activity"].isna().sum() == 8 * 20 * 50


def test_summary(dataset):
    s = dataset.summary()
    assert list(s.index) == ["0", "1", "2", "3"] and list(s.columns) == [
        "<unlabelled>",
        "running",
        "sitting",
        "walking",
    ]
    assert (s.loc["0"].to_numpy() == [40.0, 40.0, 80.0, 40.0]).all()  # seconds, over two trials of 5 x 20 s
    assert s.to_numpy().sum() * dataset.fs == dataset.n_samples


def test_to_frame_refuses_clashing_column_names(multitask):
    clash = replace(multitask, sessions=tuple(replace(s, meta={"location": "x"}) for s in multitask.sessions))
    with pytest.raises(ValueError, match="would share a column"):
        clash.to_frame()
    with pytest.raises(ValueError, match="reserved"):
        replace(multitask.task("location"), target="time")
    timed = replace(multitask, sessions=tuple(replace(s, meta={"time": "x"}) for s in multitask.sessions))
    with pytest.raises(ValueError, match="would share a column"):
        timed.to_frame()


def test_concat(dataset):
    both = concat([dataset, dataset.relabel({"running": "jogging"})], name="both")
    assert len(both.sessions) == 16
    assert "jogging" in both.classes and "running" in both.classes
    assert both.subjects[0].startswith("synthetic:")
    with pytest.raises(ValueError):
        concat([dataset, dataset.resample(25)])
    with pytest.raises(ValueError, match="Nothing"):
        concat([])


def test_concat_keeps_splits_and_refuses_merging_people(dataset):
    other = replace(dataset, name="other")
    both = concat([dataset, other])
    assert both.splits == {"default": ("synthetic:3", "other:3")}
    with pytest.raises(ValueError, match=r"Subjects \['0', '1', '2', '3'\] occur in several datasets"):
        concat([dataset, other], prefix_subjects=False)
    renamed = replace(other, sessions=tuple(replace(s, subject=f"b{s.subject}") for s in other.sessions))
    plain = concat([dataset, renamed], prefix_subjects=False)
    assert plain.subjects == ["0", "1", "2", "3", "b0", "b1", "b2", "b3"] and plain.splits == {"default": ("3",)}


def test_is_frozen(dataset):
    assert isinstance(dataset, HARDataset)
    with pytest.raises(AttributeError):
        dataset.fs = 10
    s = dataset.sessions[0]
    for array in (s.data, s.labels):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1


def test_sessions_are_read_only_views_of_the_callers_arrays():
    data, labels = np.zeros((10, 3), np.float32), np.zeros(10, np.int16)
    s = Session(subject="1", data=data, labels=labels, tasks={"location": labels})
    assert not s.data.flags.writeable and not s.labels.flags.writeable and not s.tasks["location"].flags.writeable
    assert data.flags.writeable and labels.flags.writeable  # the caller's arrays are untouched
    assert np.shares_memory(s.data, data)
    converted = Session(subject="1", data=np.zeros((10, 3)), labels=np.zeros(10, np.int64))
    assert converted.data.dtype == np.float32 and converted.labels.dtype == np.int16
    with pytest.raises(TypeError, match="integer class codes"):
        Session(subject="1", data=data, labels=np.zeros(10))
    with pytest.raises(ValueError, match="fit in int16"):
        Session(subject="1", data=data, labels=np.full(10, 40000))


# ---------------------------------------------------------------- invariants

CH = tuple(imu("wrist", modalities=("acc",)))


def _ds(data=None, labels=None, classes=("a", "b"), channels=CH, fs=50.0, **kw) -> HARDataset:
    data = np.zeros((100, 3), np.float32) if data is None else data
    labels = np.zeros(len(data), np.int16) if labels is None else labels
    return HARDataset(name="t", fs=fs, channels=channels, classes=classes,
                      sessions=(Session(subject="1", data=data, labels=labels),), **kw)  # fmt: skip


def test_invariants_are_enforced():
    _ds()  # valid
    with pytest.raises(ValueError, match="2 data columns for 3 channels"):
        _ds(data=np.zeros((100, 2), np.float32))
    with pytest.raises(ValueError, match="Duplicate channels"):
        _ds(data=np.zeros((100, 6), np.float32), channels=CH + CH)
    with pytest.raises(ValueError, match=r"codes span 5\.\.5"):
        _ds(labels=np.full(100, 5, np.int16))
    with pytest.raises(ValueError, match=r"codes span -2\.\.-2"):  # was silently read as the last class
        _ds(labels=np.full(100, -2, np.int16))
    with pytest.raises(ValueError, match="sampling rate must be positive"):
        _ds(fs=0.0)
    with pytest.raises(ValueError, match="sampling rate must be positive"):
        _ds(fs=float("nan"))
    with pytest.raises(ValueError, match="Duplicate classes"):
        _ds(classes=("a", "a"))
    ok = _ds(data=np.zeros((100, 3)), labels=np.ones(100, np.int64))  # converted to the documented types
    assert ok.sessions[0].data.dtype == np.float32 and ok.sessions[0].labels.dtype == np.int16


def test_task_invariants(multitask):
    s = multitask.sessions[0]
    bad = replace(s, tasks={"location": np.full(len(s), 7, np.int16)})
    with pytest.raises(ValueError, match=r"location label codes span 7\.\.7"):
        replace(multitask, sessions=(bad, *multitask.sessions[1:]))
    with pytest.raises(ValueError, match="Duplicate classes of task 'location'"):
        replace(multitask, tasks={"location": ("hall", "hall", "x")})
    for reserved in ("subject", "session", "time"):
        with pytest.raises(ValueError, match="reserved"):
            replace(multitask, sessions=(), tasks={reserved: ()})


# ---------------------------------------------------------------- storage


def test_float_columns_use_byte_stream_split(dataset, tmp_path):
    path = dataset.save(tmp_path / "ds")
    meta = pq.ParquetFile(path / "data.parquet").metadata
    names = [meta.schema.column(i).name for i in range(meta.num_columns)]
    encodings = {names[i]: set(meta.row_group(0).column(i).encodings) for i in range(meta.num_columns)}
    assert all("BYTE_STREAM_SPLIT" in encodings[c] for c in dataset.channel_names)
    assert json.loads((path / "dataset.json").read_text())["n_samples"] == dataset.n_samples
    assert sorted(p.name for p in path.iterdir()) == ["data.parquet", "dataset.json"]  # no temporary files


@pytest.fixture
def scratch_vocabulary(monkeypatch):
    """Registrations made by a test are forgotten after it."""
    monkeypatch.setattr(voc, "_REGISTERED", dict(voc._REGISTERED))
    monkeypatch.setattr(voc, "_REGISTERED_SITES", dict(voc._REGISTERED_SITES))
    return monkeypatch


def _custom_dataset() -> HARDataset:
    hd.register_modality("co2", "ppm", description="carbon dioxide")
    hd.register_site("greenhouse", description="a room")
    channels = (*CH, ChannelSpec(placement="greenhouse", modality="co2", axis="value", unit="ppm"))
    return _ds(data=np.zeros((100, 4), np.float32), channels=channels)


def _forget(monkeypatch) -> None:
    """As a new process would be: the registrations are unknown."""
    monkeypatch.setattr(voc, "_REGISTERED", {})
    monkeypatch.setattr(voc, "_REGISTERED_SITES", {})
    monkeypatch.setattr(voc, "_import_catalogue", lambda: False)


def test_saved_datasets_carry_their_custom_vocabulary(scratch_vocabulary, tmp_path):
    ds = _custom_dataset()
    path = ds.save(tmp_path / "ds")
    assert json.loads((path / "dataset.json").read_text())["vocabulary"] == {
        "modalities": [{"name": "co2", "unit": "ppm", "kind": "scalar", "description": "carbon dioxide"}],
        "sites": [{"name": "greenhouse", "on_body": False, "description": "a room"}],
    }
    _forget(scratch_vocabulary)
    back = HARDataset.load(path)
    assert back.channel_names == ds.channel_names and back.channels[-1].kind == "scalar"
    assert "co2" in voc._REGISTERED and "greenhouse" in voc._REGISTERED_SITES


def test_pickled_datasets_carry_their_custom_vocabulary(scratch_vocabulary):
    """What a joblib or multiprocessing worker receives works there, without registering anything."""
    blob = pickle.dumps(_custom_dataset())
    _forget(scratch_vocabulary)
    back = pickle.loads(blob)
    assert back.channels[-1].kind == "scalar"
    assert back.select(modalities=["co2"]).channel_names == ("greenhouse.co2.value",)
    hd.register_modality("door", "1", kind="binary")
    voc._REGISTERED["co2"] = voc.Modality("co2", "ppm", "binary")
    with pytest.raises(ValueError, match="registered as binary"):
        pickle.loads(blob)  # the data and this process disagree about what the channel is


def test_datasets_without_custom_channels_pickle_as_before(dataset):
    back = pickle.loads(pickle.dumps(dataset))
    assert back.fingerprint == dataset.fingerprint and back.channel_names == dataset.channel_names
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(back.sessions[0].data, dataset.sessions[0].data)


def _assert_same(a: HARDataset, b: HARDataset) -> None:
    assert a.channel_names == b.channel_names
    assert a.classes == b.classes
    assert len(a.sessions) == len(b.sessions)
    for x, y in zip(a.sessions, b.sessions, strict=True):
        assert (x.subject, dict(x.meta)) == (y.subject, dict(y.meta))
        assert x.data.dtype == np.float32
        assert x.labels.dtype == np.int16
        np.testing.assert_array_equal(x.data, y.data)
        np.testing.assert_array_equal(x.labels, y.labels)


@pytest.mark.parametrize(("rows", "groups"), [(3000, 16), (12000, 4), (2**20, 1)])
def test_save_writes_sessions_in_row_groups(dataset, tmp_path, monkeypatch, rows, groups):
    monkeypatch.setattr(dataset_module, "ROW_GROUP_ROWS", rows)
    assert {len(s) for s in dataset.sessions} == {5000}
    path = dataset.save(tmp_path / "ds")
    pf = pq.ParquetFile(path / "data.parquet")
    assert pf.metadata.num_row_groups == groups
    assert pf.schema_arrow.names[:3] == ["subject", "session", "label"]
    assert pf.schema_arrow.field(dataset.channel_names[0]).type == pa.float32()
    _assert_same(HARDataset.load(path), dataset)


def test_load_reads_single_table_files(dataset, tmp_path):
    """Files written by the original ``save`` (one table built in memory) still load."""
    path = dataset.save(tmp_path / "ds")
    lengths = np.array([len(s) for s in dataset.sessions])
    data = np.concatenate([s.data for s in dataset.sessions])
    table = {
        "subject": pa.array(np.repeat([s.subject for s in dataset.sessions], lengths)),
        "session": pa.array(np.repeat(np.arange(len(dataset.sessions), dtype=np.int32), lengths)),
        "label": pa.array(np.concatenate([s.labels for s in dataset.sessions]).astype(np.int16)),
        **{name: pa.array(np.ascontiguousarray(data[:, j])) for j, name in enumerate(dataset.channel_names)},
    }
    pq.write_table(pa.table(table), path / "data.parquet", compression="zstd", row_group_size=7000)
    _assert_same(HARDataset.load(path), dataset)


# ---------------------------------------------------------------- several tasks

SEGMENT = 20 * 50  # samples per 20 s segment of the synthetic sessions


def test_tasks_are_built_and_stored(multitask, home):
    from tests.conftest import MultiTaskBuilder

    assert multitask.target == "activity" and multitask.task_names == ("activity", "location")
    assert multitask.tasks == {"location": ("hall", "kitchen", "lounge")}
    s = multitask.sessions[0]
    assert s.tasks["location"].dtype == np.int16
    # hall, lounge, lounge, unlabelled, kitchen
    np.testing.assert_array_equal(s.tasks["location"][::SEGMENT], [0, 2, 2, -1, 1])
    assert "tasks={'location': 3}" in repr(multitask)
    again = MultiTaskBuilder(home=home).prepare()  # the processed copy
    assert again.tasks == multitask.tasks and again.target == "activity"
    for a, b in zip(again.sessions, multitask.sessions, strict=True):
        np.testing.assert_array_equal(a.tasks["location"], b.tasks["location"])


def test_single_task_datasets_are_stored_as_before(dataset, tmp_path):
    path = dataset.save(tmp_path / "ds")
    names = pq.ParquetFile(path / "data.parquet").schema_arrow.names
    assert names == ["subject", "session", "label", *dataset.channel_names]
    meta = json.loads((path / "dataset.json").read_text())
    assert "tasks" not in meta and "target" not in meta
    assert HARDataset.load(path).tasks == {}


def test_save_and_load_keep_tasks_and_target(multitask, tmp_path):
    loc = multitask.task("location")
    back = HARDataset.load(loc.save(tmp_path / "loc"))
    assert back.target == "location" and back.classes == loc.classes and back.tasks == {"activity": multitask.classes}
    for a, b in zip(back.sessions, multitask.sessions, strict=True):
        np.testing.assert_array_equal(a.labels, b.tasks["location"])
        np.testing.assert_array_equal(a.tasks["activity"], b.labels)


def test_task_makes_another_task_the_target(multitask):
    loc = multitask.task("location")
    assert loc.target == "location" and loc.classes == ("hall", "kitchen", "lounge")
    assert loc.tasks == {"activity": multitask.classes} and loc.task_names == ("location", "activity")
    np.testing.assert_array_equal(loc.sessions[0].labels, multitask.sessions[0].tasks["location"])
    np.testing.assert_array_equal(loc.sessions[0].tasks["activity"], multitask.sessions[0].labels)
    assert loc.class_durations()["kitchen"] == pytest.approx(8 * 20)
    assert loc.class_durations()["<unlabelled>"] == pytest.approx(8 * 20)
    back = loc.task("activity")
    assert back.target == "activity" and back.classes == multitask.classes and back.tasks == multitask.tasks
    assert multitask.task("activity") is multitask
    with pytest.raises(KeyError, match="No task"):
        multitask.task("room")
    merged = loc.relabel({"kitchen": "lounge"})
    assert merged.classes == ("hall", "lounge") and merged.tasks == loc.tasks
    with pytest.raises(ValueError, match="coarse"):
        loc.relabel("coarse")


def test_session_take_cuts_every_task(multitask):
    s = multitask.sessions[0]
    part = s.take(slice(10, 20))
    assert len(part) == 10 and part.meta == s.meta
    np.testing.assert_array_equal(part.tasks["location"], s.tasks["location"][10:20])
    labelled = s.take(s.labels >= 0)
    assert len(labelled) == 4 * SEGMENT and labelled.tasks["location"].shape == (4 * SEGMENT,)
    with pytest.raises(ValueError, match="location labels"):
        replace(s, tasks={"location": s.tasks["location"][:5]})


def test_dataset_checks_its_tasks(multitask):
    with pytest.raises(ValueError, match="Invalid task name"):
        replace(multitask, sessions=(), tasks={"Room": ()})
    with pytest.raises(ValueError, match="expected"):
        replace(multitask, tasks={})  # the sessions still have room labels
    with pytest.raises(ValueError, match="is the target"):
        replace(multitask, target="location")


def test_resample_keeps_every_task_aligned(multitask):
    out = multitask.resample(25)
    s, r = multitask.sessions[0], out.sessions[0]
    assert r.tasks["location"].shape == r.labels.shape == (len(s) // 2,)
    np.testing.assert_array_equal(r.tasks["location"], s.tasks["location"][::2])


def test_to_frame_has_a_column_per_task(multitask):
    df = multitask.to_frame()
    assert list(df.columns[:5]) == ["subject", "session", "time", "activity", "location"]
    assert set(df["location"].dropna().unique()) == {"hall", "kitchen", "lounge"}
    assert df["location"].isna().sum() == 8 * SEGMENT
    assert list(multitask.task("location").to_frame().columns[3:5]) == ["location", "activity"]


def test_concat_keeps_the_tasks_of_every_dataset(dataset, multitask):
    both = concat([dataset, multitask])
    assert both.tasks == multitask.tasks
    n = len(dataset.sessions)
    assert all((s.tasks["location"] == -1).all() for s in both.sessions[:n])
    np.testing.assert_array_equal(both.sessions[n].tasks["location"], multitask.sessions[0].tasks["location"])
    with pytest.raises(ValueError, match="target"):
        concat([multitask, multitask.task("location")])
