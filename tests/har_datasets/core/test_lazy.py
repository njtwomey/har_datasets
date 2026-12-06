from __future__ import annotations

import json
import subprocess
import sys
import types

import pytest

from har_datasets.core.lazy import export_names, load_export


@pytest.fixture
def package(monkeypatch):
    """A throwaway package exporting ``dumps`` (from json) and ``separator`` (os.sep, under another name)."""
    module = types.ModuleType("lazy_probe")
    module.__path__ = []  # a package without submodules
    monkeypatch.setitem(sys.modules, "lazy_probe", module)
    return module


def test_exports_load_once_and_are_kept(package):
    exports = {"dumps": "json", "separator": "os:sep"}
    assert load_export("lazy_probe", "dumps", exports) is json.dumps
    assert package.dumps is json.dumps  # kept as an attribute: the next use does not come back here
    import os

    assert load_export("lazy_probe", "separator", exports) == os.sep
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        load_export("lazy_probe", "missing", exports)
    assert {"dumps", "separator"} <= set(export_names("lazy_probe", exports))


def test_submodules_load_as_attributes():
    import har_datasets.core as core

    assert load_export("har_datasets.core", "selectors", {}).__name__ == "har_datasets.core.selectors"
    assert {"cache", "fingerprint", "windows", "Cache", "derive"} <= set(dir(core))


def test_importing_one_core_module_does_not_import_the_rest():
    code = (
        "import json, sys; import har_datasets.core.fingerprint; "
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith(('har_datasets', 'numpy', 'pandas')))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [
        "har_datasets",
        "har_datasets.core",
        "har_datasets.core.fingerprint",
        "har_datasets.core.lazy",
    ]
