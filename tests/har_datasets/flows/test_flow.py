from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from har_datasets import flows as F
from har_datasets import transforms as T
from har_datasets.core import fingerprint as fingerprint_module
from har_datasets.core.fingerprint import derive
from har_datasets.flows import AddJerk, AddMagnitude, Flow, Resample, Select, SeparateGravity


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


def test_ticker_in_flow_roundtrip_and_cache(dataset, tmp_path):
    from har_datasets.core.cache import Cache

    flow = F.Flow(
        steps=[F.Select(modalities=["acc"]), F.Resample(fs=25)],
        window=F.Ticker(every=1.0, scales=[1, 4, F.Scale(size=8, fs=5)]),
    )
    again = F.Flow.model_validate_json(flow.model_dump_json())
    assert again == flow
    assert isinstance(again.window, F.Ticker)
    assert again.window.scales[1] == F.Scale(size=4)
    # plain Window configs still validate as Window, with unchanged cache keys
    assert isinstance(F.Flow.model_validate({"window": {"size": 2, "step": 1}}).window, F.Window)
    cache = Cache(tmp_path / "cache")
    fp = dataset.with_fingerprint("src")
    w = flow(fp, cache=cache)
    assert w.scales == ("1s", "4s", "8s") and w.views["8s"].X.shape[2] == 40
    hit = flow(fp, cache=Cache(tmp_path / "cache"))
    assert hit.fingerprint == w.fingerprint
    np.testing.assert_array_equal(hit.views["8s"].X, w.views["8s"].X)
    with pytest.raises(ValueError, match="label_scale"):
        F.Ticker(every=1, scales=[1, 2], label_scale="5s")


def test_window_fingerprints_unchanged_by_new_options(dataset):
    old = '{"size":2.56,"step":1.28,"label":"mode","min_purity":0.0}'
    assert F.Window(size=2.56, step=1.28).model_dump_json() == old
    assert '"keep_unlabelled":true' in F.Window(keep_unlabelled=True).model_dump_json()
    assert F.Window.model_validate_json(F.Window(keep_unlabelled=True).model_dump_json()).keep_unlabelled
    w = F.Flow(steps=[], window=F.Window(size=2.0, step=1.0, keep_unlabelled=True))(dataset)
    assert (w.y == "").any() and w.recipe is not None


#: the JSON and cache key (from "root", package version "test") of windowings: a change invalidates caches
WINDOWS = {
    "default": (
        '{"size":2.56,"step":1.28,"label":"mode","min_purity":0.0}',
        "bbb5060126ef4c71fa2f",
    ),
    "step_none": (
        '{"size":2.0,"step":null,"label":"mode","min_purity":0.0}',
        "8e4c2fad50d4eb08103e",
    ),
    "centred": (
        '{"size":3.0,"step":1.0,"label":"center","min_purity":0.5,"keep_unlabelled":true}',
        "43cda25014918aab2f4c",
    ),
    "ticker": (
        '{"every":1.0,"scales":[{"size":1.0,"fs":null},{"size":5.0,"fs":null},{"size":20.0,"fs":10.0}],'
        '"anchor":"end","label":"mode","label_scale":null,"min_purity":0.0,"pad":false}',
        "5937275f23d41655b7fc",
    ),
    "ticker_padded": (
        '{"every":0.5,"scales":[{"size":2.0,"fs":null}],"anchor":"center","label":"anchor",'
        '"label_scale":null,"min_purity":0.0,"pad":true,"keep_unlabelled":true}',
        "639fefcf8503a2c129b8",
    ),
}
WINDOWINGS = {
    "default": F.Window(),
    "step_none": F.Window(size=2.0, step=None),
    "centred": F.Window(size=3.0, step=1.0, label="center", min_purity=0.5, keep_unlabelled=True),
    "ticker": F.Ticker(every=1.0, scales=[1, 5, F.Scale(size=20, fs=10)]),
    "ticker_padded": F.Ticker(every=0.5, scales=[2], anchor="center", label="anchor", pad=True, keep_unlabelled=True),
}


@pytest.mark.parametrize("name", sorted(WINDOWINGS))
def test_golden_window_json_and_keys(name, monkeypatch):
    monkeypatch.setattr(fingerprint_module, "PACKAGE_VERSION", "test")
    windowing, (dumped, key) = WINDOWINGS[name], WINDOWS[name]
    assert windowing.model_dump_json() == dumped
    assert type(windowing).model_validate_json(dumped) == windowing
    assert derive("root", windowing) == key


def test_a_window_without_a_step_is_keyed_as_its_size():
    assert derive("r", F.Window(size=2.0, step=None)) == derive("r", F.Window(size=2.0, step=2.0))
    assert derive("r", F.Window(size=2.0, step=None)) != derive("r", F.Window(size=2.0, step=1.0))
    assert F.Window(size=2.0, step=None).model_dump_json() != F.Window(size=2.0, step=2.0).model_dump_json()


def test_ticker_anchor(dataset):
    """``anchor`` places each window relative to its tick (it was called ``align``, which also names a step)."""
    one = F.Ticker(every=1.28, scales=[2.56], anchor="start")(dataset)
    plain = F.Window(size=2.56, step=1.28)(dataset)
    np.testing.assert_array_equal(one.X, plain.X)
    np.testing.assert_array_equal(one.start, plain.start)
    ended = F.Ticker(every=1.28, scales=[2.56])(dataset)  # the default: windows end at their tick
    assert F.Ticker(every=1.0, scales=[1]).anchor == "end" and len(ended) == len(one)
    with pytest.raises(ValidationError, match="align"):
        F.Ticker.model_validate({"every": 1.0, "scales": [1], "align": "end"})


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
