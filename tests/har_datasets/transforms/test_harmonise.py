from __future__ import annotations

import pytest

import har_datasets as hd
from har_datasets.models import build_model


def test_harmonise_and_transfer(dataset):
    from dataclasses import replace

    other = replace(dataset.relabel({"running": "jogging"}), name="other")
    a, b = hd.harmonise([dataset, other], fs=25, sites=["wrist"], modalities=["acc"])
    assert a.channel_names == b.channel_names == ("wrist.acc.x", "wrist.acc.y", "wrist.acc.z")
    assert a.fs == b.fs == 25
    # coarse groups: running and jogging both map to "running"
    assert a.classes == b.classes == ("running", "sitting", "walking")
    res = hd.fit_evaluate_transfer(a.window(2, 1), b.window(2, 1), build_model("rf_hand_crafted", fs=25))
    assert res.folds.loc[0, "accuracy"] > 0.9
    with pytest.raises(ValueError, match="no sensor at site"):
        hd.harmonise([dataset], fs=25, sites=["ankle"])
