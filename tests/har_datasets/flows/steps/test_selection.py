from __future__ import annotations

import pytest

from har_datasets.flows import Exclude, Rename


def test_exclude_and_rename_errors(dataset):
    assert Exclude().apply(dataset).channel_names == dataset.channel_names
    with pytest.raises(KeyError):
        Rename(mapping={"nope.acc.x": "wrist.acc.x"}).apply(dataset)
    with pytest.raises(ValueError, match="duplicate"):
        Rename(mapping={"chest.acc.x": "chest.acc.y"}).apply(dataset)
