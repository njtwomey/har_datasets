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
