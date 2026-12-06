from __future__ import annotations

import pytest

import har_datasets as hd
from har_datasets.core.info import ChannelSpec, imu


def test_info_validation():
    from tests.conftest import SYNTH_INFO

    base = SYNTH_INFO.model_dump()
    with pytest.raises(ValueError, match="moonwalking"):
        SYNTH_INFO.model_validate({**base, "labels": {"1": "moonwalking"}})
    with pytest.raises(ValueError, match="Duplicate channels"):
        SYNTH_INFO.model_validate({**base, "channels": [*base["channels"], base["channels"][0]]})
    with pytest.raises(ValueError, match="greater than 0"):
        SYNTH_INFO.model_validate({**base, "fs": 0})
    for bad in ("Synthetic", "syn-thetic", "synthetic\n"):
        with pytest.raises(ValueError, match="pattern"):
            SYNTH_INFO.model_validate({**base, "name": bad})
    info = SYNTH_INFO.model_validate(base)
    assert info == SYNTH_INFO and info.activities == ["running", "sitting", "walking"]
    assert info.placements == ["chest", "wrist_right"] and info.modalities == ["acc", "gyro"]


def test_channel_specs():
    with pytest.raises(ValueError, match="Invalid placement"):
        hd.ChannelSpec(placement="elbow", modality="acc", axis="x", unit="m/s^2")
    with pytest.raises(ValueError, match="Invalid placement"):
        hd.ChannelSpec(placement="wrist_up", modality="acc", axis="x", unit="m/s^2")
    c = hd.ChannelSpec(placement="wrist_left", modality="acc_lp", axis="x", unit="g")
    assert (c.site, c.side, c.kind, c.name, str(c)) == ("wrist", "left", "vector", "wrist_left.acc_lp.x", c.name)
    assert [ch.name for ch in imu("chest", modalities=("gyro",))] == ["chest.gyro.x", "chest.gyro.y", "chest.gyro.z"]
    assert imu("chest", modalities=("gyro",))[0].unit == "rad/s"


def test_derived_modalities_are_valid():
    assert ChannelSpec(placement="wrist", modality="acc_lp", axis="x", unit="m/s^2").modality == "acc_lp"
    assert ChannelSpec(placement="wrist", modality="acc_body_hp", axis="x", unit="m/s^2").name == "wrist.acc_body_hp.x"
    for bad in ["pressure", "acc.lp", "Acc_lp", "_acc"]:
        with pytest.raises(ValueError):
            ChannelSpec(placement="wrist", modality=bad, axis="x", unit="m/s^2")
