from __future__ import annotations

import pytest

import har_datasets as hd


def test_info_validation():
    from tests.conftest import SYNTH_INFO

    with pytest.raises(ValueError):
        SYNTH_INFO.model_validate({**SYNTH_INFO.model_dump(), "labels": {"1": "moonwalking"}})
    with pytest.raises(ValueError):
        hd.ChannelSpec(placement="elbow", modality="acc", axis="x", unit="m/s^2")
    with pytest.raises(ValueError):
        hd.ChannelSpec(placement="wrist_up", modality="acc", axis="x", unit="m/s^2")
    assert hd.ChannelSpec(placement="wrist_left", modality="acc", axis="x", unit="g").site == "wrist"
