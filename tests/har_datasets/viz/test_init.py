from __future__ import annotations

import importlib
import sys

import pytest


def test_missing_matplotlib_names_the_extra(monkeypatch):
    for name in list(sys.modules):
        if name.split(".")[0] == "matplotlib" or name.startswith("har_datasets.viz"):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # what an environment without the extra looks like
    with pytest.raises(ImportError, match=r"har-datasets\[viz\]"):
        importlib.import_module("har_datasets.viz")
