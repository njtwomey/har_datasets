from __future__ import annotations

import pytest

from har_datasets.flows import Filter, Relabel, Resample, Select, Trim, Union


def test_union_requires_aligned_branches(dataset):
    shifted = Union(branches=[[Select(modalities=["acc"]), Trim(start=1)], [Select(modalities=["gyro"]), Trim(end=1)]])
    with pytest.raises(ValueError, match="different labels for the same rows"):
        shifted(dataset)
    relabelled = Union(
        branches=[[Select(modalities=["acc"])], [Select(modalities=["gyro"]), Relabel(mapping={"running": None})]]
    )
    with pytest.raises(ValueError, match="different classes"):
        relabelled(dataset)
    filtered = Union(branches=[[Select(modalities=["acc"]), Filter(subjects=["1"])], [Select(modalities=["gyro"])]])
    with pytest.raises(ValueError, match="same sampling rate and sessions"):
        filtered(dataset)
    resampled = Union(branches=[[Select(modalities=["acc"]), Resample(fs=25)], [Select(modalities=["gyro"])]])
    with pytest.raises(ValueError, match="same sampling rate"):
        resampled(dataset)
    ok = Union(branches=[[Select(modalities=["acc"]), Trim(start=1)], [Select(modalities=["gyro"]), Trim(start=1)]])
    assert len(ok(dataset).channels) == 9
