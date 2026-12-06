from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core import fingerprint as fingerprint_module
from har_datasets.flows import FLOWS, Flow, get_flow

#: the cache key of each preset's windows (from "root", package version "test"): a change invalidates every cache
#: built with the preset, so make it on purpose
GOLDEN = {
    "acc_only": "640135f1a8b32450cfff",
    "body_gravity": "39a5c101f65a56ae26d5",
    "coarse": "e655a0423ab598213b0b",
    "free_living": "b935977a6f5192d1ac9a",
    "multiscale": "c25e5b6fca55c44d1b4a",
    "orientation_invariant": "21c48c6f6574f305a25d",
    "standard": "acae8ce4a0d0b2cbca12",
}


@pytest.mark.parametrize("name", sorted(FLOWS))
def test_presets_run_and_roundtrip(dataset, name):
    flow = get_flow(name)
    assert flow.description
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    if name == "free_living":  # synthetic sessions are too short for its 10 s windows at every step
        return
    w = flow(dataset)
    assert len(w) > 0 and w.fingerprint == flow.fingerprints(dataset.fingerprint)[-1] and w.recipe is not None
    assert np.isfinite(w.X).all() and set(np.unique(w.y)) <= {*w.classes, ""}
    if name == "orientation_invariant":
        assert {c.axis for c in w.channels} == {"norm"}


def test_every_preset_is_pinned():
    assert set(GOLDEN) == set(FLOWS)


@pytest.mark.parametrize("name", sorted(FLOWS))
def test_golden_preset_keys(name, monkeypatch):
    monkeypatch.setattr(fingerprint_module, "PACKAGE_VERSION", "test")
    assert get_flow(name).fingerprints("root")[-1] == GOLDEN[name]


def test_unknown_flow():
    with pytest.raises(KeyError, match="available"):
        get_flow("nope")


def test_description_is_not_part_of_the_cache_key(dataset):
    flow = get_flow("standard")
    relabelled = flow.model_copy(update={"description": "something else"})
    assert flow.fingerprints("x") == relabelled.fingerprints("x")
