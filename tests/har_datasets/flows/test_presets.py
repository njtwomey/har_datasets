from __future__ import annotations

import pytest

from har_datasets.flows import FLOWS, Flow, get_flow


@pytest.mark.parametrize("name", sorted(FLOWS))
def test_presets_run_and_roundtrip(dataset, name):
    flow = get_flow(name)
    assert flow.description
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    if name == "orientation_invariant":
        w = flow(dataset)
        assert {c.axis for c in w.channels} == {"norm"}
    elif name != "free_living":  # synthetic sessions are too short for 10 s windows at every step
        assert len(flow(dataset)) > 0


def test_unknown_flow():
    with pytest.raises(KeyError, match="available"):
        get_flow("nope")


def test_description_is_not_part_of_the_cache_key(dataset):
    flow = get_flow("standard")
    relabelled = flow.model_copy(update={"description": "something else"})
    assert flow.fingerprints("x") == relabelled.fingerprints("x")
