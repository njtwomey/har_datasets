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
