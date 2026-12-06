from __future__ import annotations

import importlib
import sys

import pytest


def test_missing_torch_names_the_extra(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("har_datasets.models.deep")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "torch", None)  # as if PyTorch were not installed
    with pytest.raises(ImportError, match=r"pip install 'har-datasets\[torch\]'"):
        importlib.import_module("har_datasets.models.deep")
