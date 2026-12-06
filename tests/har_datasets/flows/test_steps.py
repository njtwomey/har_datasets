from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from har_datasets.core import fingerprint as fingerprint_module
from har_datasets.core.dataset import HARDataset
from har_datasets.core.fingerprint import derive
from har_datasets.flows import (
    AddJerk,
    AddMagnitude,
    AddTilt,
    Align,
    Apply,
    Bandpass,
    Clip,
    Detrend,
    DropUnlabelled,
    Exclude,
    Filter,
    Flow,
    Highpass,
    Interpolate,
    Lowpass,
    MedianFilter,
    Normalise,
    RandomRotation,
    Relabel,
    Rename,
    Resample,
    Rotate,
    Select,
    SeparateGravity,
    Task,
    Trim,
    Union,
    VerticalHorizontal,
    Window,
    registered_steps,
)
from har_datasets.flows.steps import Step


def double_acc(ds: HARDataset, factor: float = 2.0) -> HARDataset:
    """A custom step used through Apply."""
    idx = [i for i, c in enumerate(ds.channels) if c.modality == "acc"]

    def fn(data: np.ndarray) -> np.ndarray:
        out = data.copy()
        out[:, idx] *= factor
        return out

    return ds.map_sessions(fn)


ALL_STEPS = [
    Exclude(modalities=["gyro"]),
    Rename(mapping={"chest.acc.x": "upper_back.acc.x"}),
    Filter(min_duration=1.0),
    Interpolate(max_gap=0.5),
    Clip(low=-50, high=50, modalities=["acc"]),
    Trim(start=0.5, end=0.5),
    DropUnlabelled(max_gap=2.0),
    Lowpass(cutoff=10),
    Highpass(cutoff=0.1, modalities=["gyro"]),
    MedianFilter(kernel=0.1),
    Detrend(type="constant", modalities=["gyro"]),
    Normalise(scope="subject"),
    VerticalHorizontal(),
    AddTilt(),
    Apply(function=f"{__name__}:double_acc", params={"factor": 3.0}),
]


@pytest.mark.parametrize("step", ALL_STEPS, ids=lambda s: s.kind)
def test_every_step_applies_and_roundtrips(dataset, step):
    out = step.apply(dataset)
    assert isinstance(out, HARDataset)
    assert out.fingerprint == derive(dataset.fingerprint, step) != dataset.fingerprint
    assert all(np.isfinite(s.data).all() for s in out.sessions)
    flow = Flow(steps=[Resample(fs=25), step], window=Window(size=2, step=1))
    again = Flow.model_validate_json(flow.model_dump_json())
    assert again == flow and again.fingerprints("x") == flow.fingerprints("x")
    w = flow(dataset)
    assert len(w) > 0 and w.fs == 25 and w.channel_names == step(dataset.resample(25)).channel_names


ROTATION = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


#: one instance of every step class, each changing something on the multi-task synthetic dataset
EVERY_STEP = [
    Select(modalities=["acc"]),
    Exclude(modalities=["gyro"]),
    Rename(mapping={"chest.acc.x": "upper_back.acc.x"}),
    Filter(subjects=["1", "2"]),
    Relabel(mapping={"running": "walking"}),
    Task(name="location"),
    Resample(fs=25),
    Interpolate(max_gap=0.5),
    Clip(low=-5, high=5),
    Trim(start=0.5, end=0.5),
    DropUnlabelled(max_gap=2.0),
    Bandpass(low=0.5, high=5),
    Lowpass(cutoff=5),
    Highpass(cutoff=0.5),
    MedianFilter(kernel=0.1),
    Detrend(),
    Normalise(),
    SeparateGravity(),
    AddMagnitude(),
    AddJerk(),
    VerticalHorizontal(),
    AddTilt(),
    Rotate(rotation=ROTATION),
    RandomRotation(seed=1),
    Align(),
    Union(branches=[[Select(modalities=["gyro"])], [Select(modalities=["acc"]), SeparateGravity()]]),
    Apply(function=f"{__name__}:double_acc", params={"factor": 3.0}),
]


def _digest(ds: HARDataset) -> str:
    h = hashlib.sha256()
    for s in ds.sessions:
        for a in (s.data, s.labels, *s.tasks.values()):
            h.update(a.tobytes())
    return h.hexdigest()


def test_every_step_class_is_covered():
    assert {type(s) for s in EVERY_STEP} == set(_step_classes())


@pytest.mark.parametrize("step", EVERY_STEP, ids=lambda s: s.kind)
def test_no_step_changes_its_input_and_outputs_are_read_only(multitask, step):
    ds = multitask.with_fingerprint("root")
    before = _digest(ds)
    out = step.apply(ds)
    assert _digest(ds) == before
    assert out is not ds and out.fingerprint not in (None, "root")
    for s in out.sessions:
        assert not s.data.flags.writeable and not s.labels.flags.writeable
        assert all(not t.flags.writeable for t in s.tasks.values())
        assert s.data.dtype == np.float32 and s.labels.dtype == np.int16


def _step_classes() -> list[type[Step]]:
    """Every built-in step class (registered or not): the subclasses of Step defined in the package that have a kind."""
    found, todo = set(), [Step]
    while todo:
        for sub in todo.pop().__subclasses__():
            todo.append(sub)
            if sub.__module__.startswith("har_datasets.flows.steps.") and "kind" in sub.model_fields:
                found.add(sub)
    return sorted(found, key=lambda c: c.__name__)


def test_every_built_in_step_is_registered():
    builtin = {k: c for k, c in registered_steps().items() if c.__module__.startswith("har_datasets.flows.steps.")}
    assert set(builtin.values()) == set(_step_classes())
    assert all(c.model_fields["kind"].default == k for k, c in builtin.items())


@pytest.mark.parametrize("cls", _step_classes(), ids=lambda c: c.__name__)
def test_every_step_documents_its_channel_names(cls):
    assert "Channels:" in (cls.__doc__ or ""), f"{cls.__name__} should say what it does to channel names"


@pytest.mark.parametrize(
    "step",
    [
        Filter(subjects=["1"], min_duration=10),
        Trim(start=1.0, end=1.0),
        DropUnlabelled(),
        Interpolate(),
        Resample(fs=20),
        Union(branches=[[Select(modalities=["gyro"])], [Select(modalities=["acc"]), SeparateGravity()]]),
        Lowpass(cutoff=5, modalities=["acc"], into="acc_lp"),
    ],
)
def test_steps_keep_every_task_aligned(multitask, step):
    out = step(multitask)
    assert out.tasks == multitask.tasks and out.target == "activity"
    assert all(s.tasks["location"].shape == s.labels.shape for s in out.sessions)


# ---------------------------------------------------------------- names a step selects by


def test_unknown_names_raise_and_absent_ones_warn(dataset):
    for step in (
        Select(modalities=["gyroo"]),
        Exclude(modalities=["gyroo"]),
        Exclude(channels=["wirst.acc.x"]),
        Lowpass(cutoff=5, modalities=["accc"]),
        AddMagnitude(modalities=["acc", "gyroo"]),
        Relabel(classes=["walkng"]),
        Relabel(mapping={"runing": "walking"}),
        Rotate(rotation=ROTATION, placements=["wirst"]),
        Align(modalities=["acc", "gyroo"]),
    ):
        with pytest.raises(ValueError, match="unknown"):
            step(dataset)
    unchanged = [
        Lowpass(cutoff=5, modalities=["mag"]),
        Normalise(modalities=["mag"]),
        Clip(low=-1, high=1, modalities=["mag"]),
        AddMagnitude(modalities=["mag"]),
        AddJerk(modalities=["mag"]),
        Exclude(modalities=["mag"]),
        Exclude(channels=["wrist_right.acc.q"]),
    ]
    for step in unchanged:  # a standard flow applied to a dataset without magnetometers
        with pytest.warns(UserWarning, match="not in this dataset"):
            out = step(dataset)
        assert out.channel_names == dataset.channel_names
        np.testing.assert_array_equal(out.sessions[0].data, dataset.sessions[0].data)
    with pytest.warns(UserWarning, match=r"classes \['lying'\] not in this dataset"):
        assert Relabel(classes=["walking", "lying"])(dataset).classes == ("walking",)


def test_parameters_are_checked_when_a_step_is_made():
    bad = [
        lambda: Lowpass(cutoff=5, order=0),
        lambda: Highpass(cutoff=0),
        Bandpass,
        lambda: Bandpass(low=5, high=1),
        lambda: Bandpass(low=-1),
        lambda: Clip(low=1, high=0),
        lambda: SeparateGravity(cutoff=0),
        lambda: SeparateGravity(order=0),
        lambda: VerticalHorizontal(cutoff=-1),
        lambda: AddTilt(cutoff=0),
        lambda: RandomRotation(seed=-1),
        lambda: AddMagnitude(order=0),
        lambda: Filter(min_duration=0),
    ]
    for make in bad:
        with pytest.raises(ValueError):
            make()
    assert Bandpass(high=3).low is None and Bandpass(low=0.5).high is None and Clip(low=1, high=1).low == 1


def test_non_finite_parameters_survive_json():
    m = AddMagnitude(order=float("inf"))
    assert m.order == "inf" and AddMagnitude.model_validate_json(m.model_dump_json()) == m
    clip = Clip(high=float("inf"))
    assert json.loads(clip.model_dump_json())["high"] == "Infinity"
    assert Clip.model_validate_json(clip.model_dump_json()).high == float("inf")
    assert derive("r", clip) != derive("r", Clip(high=None))
    assert derive("r", Clip(low=float("-inf"))) != derive("r", Clip(low=None))
    flow = Flow(steps=[Clip(low=float("-inf"), high=float("inf"))], window=Window(size=2.0, step=1.0))
    again = Flow.model_validate_json(flow.model_dump_json())
    assert again == flow and again.fingerprints("x") == flow.fingerprints("x")
    assert json.loads(flow.recipe("x"))["flow"]["steps"][0]["high"] == "Infinity"


#: the JSON and the cache key (derived from "root" with the package version set to "test") of every step in
#: EVERY_STEP: a change here invalidates caches, so make it on purpose (and bump CACHE_VERSION when a step behaves
#: differently with unchanged JSON). Apply's key also hashes its function's source, so only its JSON is pinned.
GOLDEN = {
    "select": (
        '{"kind":"select","sites":null,"placements":null,"modalities":["acc"],"axes":null,"channels":null}',
        "413c2ec57de08c803845",
    ),
    "exclude": (
        '{"kind":"exclude","sites":null,"placements":null,"modalities":["gyro"],"axes":null,"channels":null}',
        "34e59b010fefc8ff043d",
    ),
    "rename": (
        '{"kind":"rename","mapping":{"chest.acc.x":"upper_back.acc.x"}}',
        "ca22f05ad3f579449d82",
    ),
    "filter": (
        '{"kind":"filter","subjects":["1","2"],"where":null,"min_duration":null}',
        "bbff3d7492656f76949f",
    ),
    "relabel": (
        '{"kind":"relabel","mapping":{"running":"walking"},"classes":null}',
        "f1cb30c4cbf23fedf5e2",
    ),
    "task": (
        '{"kind":"task","name":"location"}',
        "da64234962614b1aab7f",
    ),
    "resample": (
        '{"kind":"resample","fs":25.0}',
        "d2ee92596a61b99efd93",
    ),
    "interpolate": (
        '{"kind":"interpolate","max_gap":0.5}',
        "ea695b254e593a640f26",
    ),
    "clip": (
        '{"kind":"clip","low":-5.0,"high":5.0,"modalities":null}',
        "ac93bf39f4be48f91ddc",
    ),
    "trim": (
        '{"kind":"trim","start":0.5,"end":0.5}',
        "13afe88371d19821313e",
    ),
    "drop_unlabelled": (
        '{"kind":"drop_unlabelled","max_gap":2.0}',
        "614fd3a4c25563fa375c",
    ),
    "bandpass": (
        '{"kind":"bandpass","low":0.5,"high":5.0,"order":4,"modalities":null}',
        "e6b560d326f0a6dec5db",
    ),
    "lowpass": (
        '{"kind":"lowpass","cutoff":5.0,"order":4,"modalities":null}',
        "0ae1a82319c56dc31053",
    ),
    "highpass": (
        '{"kind":"highpass","cutoff":0.5,"order":4,"modalities":null}',
        "354238c6b504374e73ba",
    ),
    "median_filter": (
        '{"kind":"median_filter","kernel":0.1,"modalities":null}',
        "44bf61faa75056eee2c9",
    ),
    "detrend": (
        '{"kind":"detrend","type":"linear","modalities":null}',
        "ac4f4da4d6cd965c8bdd",
    ),
    "normalise": (
        '{"kind":"normalise","method":"zscore","scope":"session","modalities":null}',
        "a7f43202ac52d006769f",
    ),
    "separate_gravity": (
        '{"kind":"separate_gravity","cutoff":0.3,"order":3}',
        "2ff99b5175e73c8e0898",
    ),
    "add_magnitude": (
        '{"kind":"add_magnitude","modalities":["acc","gyro"],"order":2.0}',
        "fa021b7919d4daf7fe59",
    ),
    "add_jerk": (
        '{"kind":"add_jerk","modalities":["acc"]}',
        "cdb16ef5585d58479b2b",
    ),
    "vertical_horizontal": (
        '{"kind":"vertical_horizontal","modalities":["acc"],"cutoff":0.3,"keep":true}',
        "6d498f0e560ad7ec3d14",
    ),
    "add_tilt": (
        '{"kind":"add_tilt","modalities":["acc"],"cutoff":0.3}',
        "3da5a71c68c8816b5444",
    ),
    "rotate": (
        '{"kind":"rotate","rotation":[[0.0,-1.0,0.0],[1.0,0.0,0.0],[0.0,0.0,1.0]],"placements":null}',
        "7521dded1651c6e9d0b1",
    ),
    "random_rotation": (
        '{"kind":"random_rotation","by":"session","rotations":"any","seed":1,"placements":null}',
        "fb33177b7f8ec29bf765",
    ),
    "align": (
        '{"kind":"align","by":"session","rotations":"any","placements":null,"modalities":["acc","gyro"]}',
        "d08c7673ca9eba4c944e",
    ),
    "union": (
        '{"kind":"union","branches":[[{"kind":"select","sites":null,"placements":null,'
        '"modalities":["gyro"],"axes":null,"channels":null}],[{"kind":"select","sites":null,'
        '"placements":null,"modalities":["acc"],"axes":null,"channels":null},{"kind":"separate_gravity",'
        '"cutoff":0.3,"order":3}]]}',
        "fb7a1c8eb8a37ef8d518",
    ),
    "apply": (
        '{"kind":"apply","function":"tests.har_datasets.flows.test_steps:double_acc",'
        '"params":{"factor":3.0},"version":"1"}',
        None,
    ),
}


@pytest.mark.parametrize("step", EVERY_STEP, ids=lambda s: s.kind)
def test_golden_json_and_keys(step, monkeypatch):
    monkeypatch.setattr(fingerprint_module, "PACKAGE_VERSION", "test")
    dumped, key = GOLDEN[step.kind]
    assert step.model_dump_json() == dumped
    assert type(step).model_validate_json(dumped) == step
    if key is not None:
        assert derive("root", step) == key
