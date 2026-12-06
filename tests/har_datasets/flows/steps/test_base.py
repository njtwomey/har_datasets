from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pytest
from pydantic import ValidationError

import har_datasets as hd
from har_datasets.core import vocabulary as voc
from har_datasets.core.dataset import HARDataset, Session
from har_datasets.core.info import ChannelSpec, imu
from har_datasets.flows import (
    AddJerk,
    AddMagnitude,
    Flow,
    Highpass,
    Lowpass,
    Pool,
    Select,
    Union,
    Window,
    register_step,
    registered_steps,
)
from har_datasets.flows.steps import Step, base


@pytest.fixture
def registry(monkeypatch):
    """A copy of the step registry, so steps registered by a test do not outlive it."""
    monkeypatch.setattr(base, "_STEPS", dict(base._STEPS))
    return base._STEPS


def _scale_step() -> type[Step]:
    """A user-defined step (defined anew for each test that registers it)."""

    class Scale(Step):
        """Multiply every channel by ``factor``.

        Channels: unchanged.
        """

        kind: Literal["test_scale"] = "test_scale"
        factor: float = 2.0

        def __call__(self, ds: HARDataset) -> HARDataset:
            return ds.map_sessions(lambda data: data * self.factor)

    return Scale


def test_a_registered_custom_step_round_trips_through_flow_json(registry, dataset):
    Scale = register_step(_scale_step())
    assert registered_steps()["test_scale"] is Scale
    flow = Flow(
        steps=[
            Select(modalities=["acc"]),
            Scale(factor=3.0),
            Union(branches=[[Scale()], [Lowpass(cutoff=5, into="acc_lp"), Select(modalities=["acc_lp"])]]),
        ],
        window=Window(size=2.0, step=1.0),
    )
    again = Flow.model_validate_json(flow.model_dump_json())
    assert again == flow and isinstance(again.steps[1], Scale) and again.steps[1].factor == 3.0
    assert isinstance(again.steps[2], Union) and isinstance(again.steps[2].branches[0][0], Scale)
    assert again.fingerprints("src") == flow.fingerprints("src")
    assert '"kind":"test_scale","factor":3.0' in flow.model_dump_json()
    w = again(dataset)
    plain = Flow(steps=[Select(modalities=["acc"])], window=Window(size=2.0, step=1.0))(dataset)
    n = len(plain.channels)
    assert w.channel_names[:n] == plain.channel_names and len(w.channels) == 2 * n
    np.testing.assert_allclose(w.X[:, :n], 3 * plain.X * 2, rtol=1e-5)  # x3, then x2 in the first branch
    pool = Pool(fs=25, steps=[Scale()])
    assert Pool.model_validate_json(pool.model_dump_json()) == pool


def test_an_unknown_kind_names_the_registered_ones():
    with pytest.raises(ValidationError, match=r"Unknown step kind 'teleport'; registered kinds: .*lowpass.*select"):
        Flow.model_validate({"steps": [{"kind": "teleport"}]})
    with pytest.raises(ValidationError, match="A step needs a 'kind'"):
        Flow.model_validate({"steps": [{"cutoff": 5}]})
    with pytest.raises(ValidationError, match=r"steps\.0\.cutoff"):  # a known kind is validated as that step
        Flow.model_validate({"steps": [{"kind": "lowpass", "cutoff": -1}]})
    with pytest.raises(ValidationError, match="must be a Step or a mapping"):
        Flow.model_validate({"steps": [42]})


def test_steps_must_be_registered_to_be_used(registry):
    Scale = _scale_step()
    with pytest.raises(ValidationError, match="Scale is not a registered step"):
        Flow(steps=[Scale()])
    register_step(Scale)
    assert Flow(steps=[Scale()]).steps[0] == Scale()

    class Narrow(Lowpass):  # reuses Lowpass's kind: read back from JSON it would be a Lowpass
        """A Lowpass by another name. Channels: unchanged."""

    with pytest.raises(ValidationError, match="Narrow is not a registered step"):
        Flow(steps=[Narrow(cutoff=1)])


def test_kinds_are_unique_and_required(registry):
    Scale = register_step(_scale_step())
    again = register_step(_scale_step())  # the same class defined again (a notebook cell re-run) replaces it
    assert registered_steps()["test_scale"] is again is not Scale

    class Other(Step):
        """Channels: unchanged."""

        kind: Literal["test_scale"] = "test_scale"

    with pytest.raises(ValueError, match="already registered by"):
        register_step(Other)

    class Kindless(Step):
        """Channels: unchanged."""

    with pytest.raises(TypeError, match="needs a field naming its kind"):
        register_step(Kindless)


def test_the_registry_is_restored_after_each_test():
    assert "test_scale" not in registered_steps()


# ---------------------------------------------------------------- writing into new channels, default modalities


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


def test_default_modalities_apply_to_those_present(dataset):
    acc_only = dataset.select(modalities="acc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = AddMagnitude()(acc_only)  # its default ["acc", "gyro"]: no gyroscope here, and that is fine
    assert out.channel_names[-1] == "chest.acc.norm"
    gyro_only = dataset.select(modalities="gyro")
    with pytest.warns(UserWarning, match=r"none of its default modalities \['acc'\]"):
        assert AddJerk()(gyro_only) is gyro_only
    with pytest.warns(UserWarning, match=r"modalities \['mag'\] not in this dataset"):  # chosen, so expected
        AddMagnitude(modalities=["acc", "mag"])(acc_only)


@pytest.fixture
def binary(monkeypatch):
    """A dataset with an accelerometer and a binary (door) channel."""
    monkeypatch.setattr(voc, "_REGISTERED", dict(voc._REGISTERED))
    monkeypatch.setattr(voc, "_REGISTERED_SITES", dict(voc._REGISTERED_SITES))
    hd.register_modality("door", "1", kind="binary")
    channels = (
        *imu("wrist", modalities=("acc",)),
        ChannelSpec(placement="chest", modality="door", axis="value", unit="1"),
    )
    rng = np.random.default_rng(0)
    data = np.c_[rng.normal(size=(2000, 3)), (np.arange(2000) % 100 < 50)].astype(np.float32)
    s = Session(subject="1", data=data, labels=np.zeros(2000, np.int16))
    return HARDataset(name="home", fs=50.0, channels=channels, classes=("walking",), sessions=(s,))


def test_into_on_a_named_binary_modality_filters_the_copy(binary):
    in_place = Lowpass(cutoff=1, modalities=["door"])(binary)
    copied = Lowpass(cutoff=1, modalities=["door"], into="door_lp")(binary)
    raw = binary.sessions[0].data[:, 3]
    assert copied.channel_names[-1] == "chest.door_lp.value"
    np.testing.assert_array_equal(copied.sessions[0].data[:, 3], raw)  # the input is kept
    assert not np.allclose(copied.sessions[0].data[:, -1], raw)  # the copy is filtered, as in place
    np.testing.assert_allclose(copied.sessions[0].data[:, -1], in_place.sessions[0].data[:, 3])
    untouched = Lowpass(cutoff=1)(binary)  # binary channels are left alone unless named
    np.testing.assert_array_equal(untouched.sessions[0].data[:, 3], raw)
