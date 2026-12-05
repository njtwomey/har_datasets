from __future__ import annotations

import numpy as np
import pytest

from har_datasets import flows as F
from har_datasets import transforms as T


def test_flow_equivalent_to_functions(dataset):
    flow = F.Flow(
        steps=[F.Select(modalities=["acc"]), F.Resample(fs=25), F.AddMagnitude(modalities=["acc"])],
        window=F.Window(size=2.0, step=1.0),
    )
    by_flow = flow(dataset)
    by_hand = T.add_magnitude(dataset.select(modalities="acc").resample(25), ["acc"]).window(2.0, 1.0)
    np.testing.assert_array_equal(by_flow.X, by_hand.X)
    np.testing.assert_array_equal(by_flow.y, by_hand.y)


def test_flow_serialisation_roundtrip():
    flow = F.Flow(
        steps=[
            F.Filter(where={"trial": "0"}),
            F.Select(sites=["wrist"]),
            F.Bandpass(high=10),
            F.SeparateGravity(),
            F.AddJerk(modalities=["acc_body"]),
            F.Relabel(mapping={"running": "walking"}),
        ],
        window=F.Window(size=3, step=None, label="center"),
    )
    again = F.Flow.model_validate_json(flow.model_dump_json())
    assert again == flow
    with pytest.raises(ValueError):
        F.Flow.model_validate({"steps": [{"kind": "teleport"}]})


def test_flow_steps_apply(dataset):
    flow = F.Flow(
        steps=[F.Filter(where={"trial": "0"}), F.Relabel(mapping={"running": "walking"}), F.Bandpass(low=0.1, high=10)]
    )
    out = flow.transform(dataset)
    assert len(out.sessions) == 4
    assert out.classes == ("sitting", "walking")


def test_union_step_and_magnitude_order(dataset):
    from har_datasets.flows import AddMagnitude, Flow, Resample, Select, SeparateGravity, Union, Window

    flow = Flow(
        steps=[
            Resample(fs=25),
            Union(
                branches=[
                    [Select(modalities=["gyro"]), AddMagnitude(modalities=["gyro"], order=1)],
                    [Select(modalities=["acc"]), SeparateGravity()],
                ]
            ),
        ],
        window=Window(size=2.0, step=1.0),
    )
    again = Flow.model_validate_json(flow.model_dump_json())
    assert again == flow
    w = again(dataset)
    modalities = {c.modality for c in w.channels}
    assert modalities == {"gyro", "acc_body", "acc_grav"}
    assert any(c.axis == "norm1" for c in w.channels)
