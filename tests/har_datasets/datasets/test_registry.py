from __future__ import annotations

import os

import pytest

import har_datasets as hd
from har_datasets.core.vocabulary import ACTIVITIES

REAL = [n for n in hd.list_datasets() if n != "synthetic"]


def test_registry_not_empty():
    assert "usc_had" in REAL


@pytest.mark.parametrize("name", REAL)
def test_info_consistent(name):
    info = hd.get_info(name)
    assert info.name == name
    assert info.files and all(f.sha256 for f in info.files), "pin sha256 for every remote file"
    assert info.activities and set(info.activities) <= set(ACTIVITIES)
    assert info.channels
    assert info.citation.startswith("@")
    for subjects in info.splits.values():
        assert subjects


@pytest.mark.network
@pytest.mark.parametrize("name", REAL)
def test_prepare_real_dataset(name):
    if not os.environ.get("HAR_TEST_NETWORK"):
        pytest.skip("set HAR_TEST_NETWORK=1 to download and build real datasets")
    ds = hd.load(name)
    assert len(ds.subjects) == ds.info.n_subjects
    w = ds.resample(25).window(2.56, 1.28)
    assert len(w) > 100
