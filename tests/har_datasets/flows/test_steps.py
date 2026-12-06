from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.flows import (
    AddJerk,
    AddMagnitude,
    AddTilt,
    AnyStep,
    Apply,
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
    Rename,
    Resample,
    Select,
    SeparateGravity,
    Trim,
    Union,
    VerticalHorizontal,
    Window,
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
    assert out.fingerprint is not None and out.fingerprint != dataset.fingerprint
    assert all(np.isfinite(s.data).all() for s in out.sessions)
    flow = Flow(steps=[Resample(fs=25), step], window=Window(size=2, step=1))
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    assert len(flow(dataset)) > 0


def test_apply_scales_and_versions(dataset):
    a = Apply(function=f"{__name__}:double_acc", params={"factor": 3.0})
    out = a.apply(dataset)
    i = dataset.channel_names.index("chest.acc.x")
    np.testing.assert_allclose(out.sessions[0].data[:, i], 3 * dataset.sessions[0].data[:, i], rtol=1e-6)
    bumped = a.model_copy(update={"version": "2"}).apply(dataset)
    assert bumped.fingerprint != out.fingerprint


def test_exclude_and_rename_errors(dataset):
    assert Exclude().apply(dataset).channel_names == dataset.channel_names
    with pytest.raises(KeyError):
        Rename(mapping={"nope.acc.x": "wrist.acc.x"}).apply(dataset)
    with pytest.raises(ValueError, match="duplicate"):
        Rename(mapping={"chest.acc.x": "chest.acc.y"}).apply(dataset)


def _step_classes() -> list[type[Step]]:
    return list(AnyStep.__value__.__args__[0].__args__)


@pytest.mark.parametrize("cls", _step_classes(), ids=lambda c: c.__name__)
def test_every_step_documents_its_channel_names(cls):
    assert "Channels:" in (cls.__doc__ or ""), f"{cls.__name__} should say what it does to channel names"


def test_into_keeps_the_input_and_adds_named_copies(dataset):
    plain = Lowpass(cutoff=2, modalities=["acc"]).apply(dataset)
    named = Lowpass(cutoff=2, modalities=["acc"], into="acc_lp").apply(dataset)
    acc = [c for c in dataset.channel_names if ".acc." in c]
    assert named.channel_names == (*dataset.channel_names, *(c.replace(".acc.", ".acc_lp.") for c in acc))
    for c in acc:  # the input is kept as it was, the copy is what the in-place step makes
        i, j, k = (
            dataset.channel_names.index(c),
            named.channel_names.index(c.replace(".acc.", ".acc_lp.")),
            plain.channel_names.index(c),
        )
        np.testing.assert_array_equal(
            named.sessions[0].data[:, named.channel_names.index(c)], dataset.sessions[0].data[:, i]
        )
        np.testing.assert_allclose(named.sessions[0].data[:, j], plain.sessions[0].data[:, k])
    assert named.channels[-1].unit == dataset.channels[dataset.channel_names.index(acc[-1])].unit
    both = Highpass(cutoff=0.5, modalities=["acc", "gyro"], into="{modality}_hp").apply(dataset)
    assert {c.modality for c in both.channels} == {"acc", "gyro", "acc_hp", "gyro_hp"}
    with pytest.raises(ValueError, match="Duplicate channels"):
        Lowpass(cutoff=2, modalities=["acc"], into="acc").apply(dataset)
    with pytest.raises(ValueError, match="known modality followed by"):
        Lowpass(cutoff=2, modalities=["acc"], into="pressure").apply(dataset)


def test_new_options_leave_existing_cache_keys_alone():
    assert "into" not in Lowpass(cutoff=2).model_dump_json()
    assert "into" in Lowpass(cutoff=2, into="acc_lp").model_dump_json()
    assert SeparateGravity().model_dump_json() == '{"kind":"separate_gravity","cutoff":0.3,"order":3}'
    flow = Flow(steps=[Lowpass(cutoff=2, into="{modality}_lp"), SeparateGravity(body="acc_dyn")])
    assert Flow.model_validate_json(flow.model_dump_json()) == flow


def test_separate_gravity_names_and_union(dataset):
    out = SeparateGravity(body="acc_dyn", gravity="acc_static").apply(dataset)
    assert "chest.acc_dyn.x" in out.channel_names and "chest.acc_static.x" in out.channel_names
    assert not any(".acc." in c for c in out.channel_names)
    raw_and_smooth = Union(
        branches=[[Select(modalities=["acc"])], [Select(modalities=["acc"]), Lowpass(cutoff=1, into="acc_lp")]]
    )
    with pytest.raises(ValueError, match="Duplicate channels"):  # the second branch keeps acc too
        raw_and_smooth.apply(dataset)
    ok = Union(branches=[[Select(modalities=["gyro"])], [Select(modalities=["acc"]), Lowpass(cutoff=1, into="acc_lp")]])
    assert {c.modality for c in ok.apply(dataset).channels} == {"gyro", "acc", "acc_lp"}


def test_derived_modalities_are_valid():
    assert ChannelSpec(placement="wrist", modality="acc_lp", axis="x", unit="m/s^2").modality == "acc_lp"
    assert ChannelSpec(placement="wrist", modality="acc_body_hp", axis="x", unit="m/s^2").name == "wrist.acc_body_hp.x"
    for bad in ["pressure", "acc.lp", "Acc_lp", "_acc"]:
        with pytest.raises(ValueError):
            ChannelSpec(placement="wrist", modality=bad, axis="x", unit="m/s^2")


def test_flow_trace(dataset):
    flow = Flow(
        steps=[
            Select(modalities=["acc"]),
            Resample(fs=25),
            SeparateGravity(),
            AddMagnitude(modalities=["acc_body"]),
            AddJerk(modalities=["acc_body"]),
        ]
    )
    trace = flow.trace(dataset)
    assert list(trace["step"]) == ["(input)", "select", "resample", "separate_gravity", "add_magnitude", "add_jerk"]
    assert trace["added"][2] == [] and trace["removed"][2] == [] and trace["fs"][2] == 25
    assert "chest.acc_body.x" in trace["added"][3] and "chest.acc.x" in trace["removed"][3]
    assert trace["added"][4] == ["wrist_right.acc_body.norm", "chest.acc_body.norm"]
    assert "chest.acc_body.dnorm" in trace["added"][5]  # jerk of the magnitude: order matters
    assert trace["channels"].iloc[-1] == len(flow.transform(dataset).channels)


def test_orientation_steps(dataset):
    from har_datasets.flows import Align, RandomRotation, Rotate
    from har_datasets.transforms.orientation import cube_rotations

    flow = Flow(steps=[RandomRotation(seed=1, rotations="cube"), Align(rotations="cube")], window=Window(size=2.0))
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    once, again = RandomRotation(seed=1)(dataset), RandomRotation(seed=1)(dataset)
    other = RandomRotation(seed=2)(dataset)
    np.testing.assert_array_equal(once.sessions[0].data, again.sessions[0].data)
    assert not np.allclose(once.sessions[0].data, other.sessions[0].data)
    assert once.channel_names == dataset.channel_names
    r = cube_rotations()[4]
    turned = Rotate(rotation=r.tolist(), placements=["chest"])(dataset)
    chest = [dataset.channel_names.index(f"chest.acc.{a}") for a in "xyz"]
    np.testing.assert_allclose(turned.sessions[0].data[:, chest], dataset.sessions[0].data[:, chest] @ r.T, atol=1e-5)
    with pytest.raises(ValueError, match="mirror"):
        Rotate(rotation=[[1, 0, 0], [0, 1, 0], [0, 0, -1]])
    assert len(flow(dataset)) == len(dataset.window(2.0, 1.28))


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
