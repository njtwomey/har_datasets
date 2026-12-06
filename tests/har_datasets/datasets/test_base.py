from __future__ import annotations

import numpy as np
import pytest

import har_datasets as hd


def test_builder_rejects_bad_data(home):
    from tests.conftest import SyntheticBuilder

    class Bad(SyntheticBuilder):
        def generate_sessions(self, root):
            yield hd.RawSession(subject="0", data=np.full((10, 9), np.nan), labels=["1"] * 10)

    with pytest.raises(ValueError, match="non-finite"):
        Bad(home=home).build()

    class UnknownLabel(SyntheticBuilder):
        def generate_sessions(self, root):
            yield hd.RawSession(subject="0", data=np.zeros((10, 9)), labels=["7"] * 10)

    with pytest.raises(KeyError, match="native labels"):
        UnknownLabel(home=home).build()


def test_builder_encodes_tasks(home):
    from tests.conftest import MultiTaskBuilder, SyntheticBuilder

    def session(**tasks):
        return hd.RawSession(subject="0", data=np.zeros((10, 9)), labels=["1"] * 10, tasks=tasks)

    class Undeclared(SyntheticBuilder):
        def generate_sessions(self, root):
            yield session(location=["h"] * 10)

    with pytest.raises(KeyError, match=r"not declared in info\.tasks"):
        Undeclared(home=home).build()

    class UnknownRoom(MultiTaskBuilder):
        def generate_sessions(self, root):
            yield session(location=["x"] * 10)

    with pytest.raises(KeyError, match="native location labels"):
        UnknownRoom(home=home).build()

    class WrongLength(MultiTaskBuilder):
        def generate_sessions(self, root):
            yield session(location=["h"] * 5)

    with pytest.raises(ValueError, match="location labels"):
        WrongLength(home=home).build()

    class NoRooms(MultiTaskBuilder):
        def generate_sessions(self, root):
            yield session()

    ds = NoRooms(home=home).build()
    assert ds.tasks == {"location": ("hall", "kitchen", "lounge")}
    assert (ds.sessions[0].tasks["location"] == -1).all()
