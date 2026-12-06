from __future__ import annotations

import pytest

from har_datasets.flows import Flow, Lowpass, Select, SeparateGravity, Union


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
