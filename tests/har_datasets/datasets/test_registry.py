from __future__ import annotations

import json
import os

import pytest
from tests.har_datasets.datasets.catalogue.test_golden_statistics import GOLDEN, statistics

import har_datasets as hd
from har_datasets.core.activities import ACTIVITIES

REAL = [n for n in hd.list_datasets() if n != "synthetic"]


def test_registry_not_empty():
    assert "usc_had" in REAL


@pytest.mark.parametrize("name", REAL)
def test_info_consistent(name):
    info = hd.get_info(name)
    assert info.name == name
    assert info.files and all(f.sha256 for f in info.files), "pin sha256 for every remote file"
    assert info.license, "record the licence (or that none is stated, and where you looked)"
    assert info.activities and set(info.activities) <= set(ACTIVITIES)
    assert info.channels
    assert info.citation.startswith("@")
    for subjects in info.splits.values():
        assert subjects


@pytest.mark.network
@pytest.mark.parametrize("name", REAL)
def test_prepare_real_dataset(name):
    """Download (if needed) and build a dataset, and compare it with the committed statistics."""
    if not os.environ.get("HAR_TEST_NETWORK"):
        pytest.skip("set HAR_TEST_NETWORK=1 to download and build real datasets")
    ds = hd.load(name)
    expected = json.loads(GOLDEN.read_text())[name]
    got = statistics(ds)
    for key in ("fs", "subjects", "sessions", "samples"):
        assert got[key] == expected[key], key
    assert got["seconds"] == pytest.approx(expected["seconds"], abs=0.011)
