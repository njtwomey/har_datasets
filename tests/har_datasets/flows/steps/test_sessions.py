from __future__ import annotations

import numpy as np
import pytest

from har_datasets.flows import Filter, Flow, Relabel, Resample, Task, Trim, Window


def test_task_step_and_relabelling_another_task(multitask):
    from har_datasets.flows import Relabel, Task

    loc = Task(name="location").apply(multitask.with_fingerprint("src"))
    assert loc.target == "location" and loc.fingerprint not in (None, "src")
    merged = Relabel(task="location", mapping={"kitchen": "lounge"})(multitask)
    assert merged.target == "activity" and merged.classes == multitask.classes
    assert merged.tasks == {"location": ("hall", "lounge")}
    only = Relabel(task="location", mapping={}, classes=["hall"])(multitask)
    assert only.tasks == {"location": ("hall",)} and only.target == "activity"
    # a Relabel without task serialises as before, so the cache keys of existing flows are unchanged
    assert Relabel(mapping={"a": "b"}).model_dump_json() == '{"kind":"relabel","mapping":{"a":"b"},"classes":null}'
    flow = Flow(steps=[Task(name="location"), Resample(fs=25)], window=Window(size=2.0, step=1.0))
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    w = flow(multitask)
    assert w.target == "location" and (w.y != "").all() and set(w.tasks) == {"activity"}
    with pytest.raises(KeyError, match="No task"):
        Task(name="room")(multitask)


def test_filter_checks_subjects_and_metadata(dataset):
    with pytest.warns(UserWarning, match=r"subjects \['99'\]"):
        assert Filter(subjects=["1", "99"])(dataset).subjects == ["1"]
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="no session matches"):
        Filter(subjects=["99"])(dataset)
    with pytest.warns(UserWarning, match="metadata keys"), pytest.raises(ValueError, match="no session matches"):
        Filter(where={"scenario": "ideal"})(dataset)
    with pytest.raises(ValueError, match="no session matches"):
        Filter(where={"trial": "7"})(dataset)
    assert len(Filter(where={"trial": ["1", "0"]})(dataset).sessions) == 8


# ---------------------------------------------------------------- parameters


def test_trim_that_leaves_nothing_raises(dataset):
    with pytest.raises(ValueError, match="leaves nothing"):
        Trim(start=1e9)(dataset)


# ---------------------------------------------------------------- behaviour


def test_relabel_another_task_without_a_mapping(multitask):
    only = Relabel(task="location", classes=["hall"])(multitask)
    assert only.tasks == {"location": ("hall",)} and only.target == "activity" and only.classes == multitask.classes
    loc = Task(name="location")(multitask)
    assert Relabel(classes=["kitchen"])(loc).classes == ("kitchen",)  # the target is the room: no coarse mapping
    with pytest.raises(ValueError, match="coarse"):
        Relabel(task="location", mapping="coarse")(multitask)
    assert Relabel()(multitask).classes == ("running", "sitting", "walking")  # activities: their coarse groups
    assert Relabel().mapping is None and Relabel(mapping="coarse").model_dump_json() != Relabel().model_dump_json()


def _task_codes(ds, task):
    return np.concatenate([s.tasks[task] for s in ds.sessions])


def test_relabel_gives_unlabelled_samples_a_class(multitask):
    rooms = np.asarray(multitask.tasks["location"])
    original = _task_codes(multitask, "location")
    hall = original == list(rooms).index("hall")
    dropped = Relabel(task="location", mapping={"hall": None})(multitask)
    before = _task_codes(dropped, "location")
    assert (before[hall] < 0).all()

    null = Relabel(task="location", unlabelled="null")(dropped)
    assert null.target == "activity" and null.tasks["location"] == ("kitchen", "lounge", "null")
    names = np.asarray(null.tasks["location"])[_task_codes(null, "location")]
    expected = np.where(before < 0, "null", np.asarray(dropped.tasks["location"])[before])
    np.testing.assert_array_equal(names, expected)
    assert (_task_codes(null, "location") >= 0).all()

    # in one step, what the mapping drops stays unlabelled; only samples that had no label get the class
    same = Relabel(task="location", mapping={"hall": None}, unlabelled="null")(multitask)
    after = _task_codes(same, "location")
    assert (after[hall] < 0).all()
    np.testing.assert_array_equal(
        np.asarray(same.tasks["location"])[after[~hall]],
        np.where(original[~hall] < 0, "null", rooms[original[~hall]]),
    )


def test_relabel_unlabelled_is_left_out_of_json_unless_set():
    assert "unlabelled" not in Relabel(task="gestures").model_dump_json()
    step = Relabel(task="gestures", unlabelled="null")
    assert Relabel.model_validate_json(step.model_dump_json()) == step
    with pytest.raises(ValueError):
        Relabel(unlabelled="")
