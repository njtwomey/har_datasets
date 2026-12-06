"""The package's lazy top level: ``import har_datasets`` loads names on first use, and loads nothing heavy."""

from __future__ import annotations

import json
import subprocess
import sys

import har_datasets as hd

#: what ``import har_datasets`` must not import (each costs from tens of milliseconds to seconds)
HEAVY = ["sklearn", "scipy", "pandas", "pyarrow", "joblib", "torch", "lightning", "matplotlib", "PyEMD", "pywt"]


def _fresh(code: str) -> dict[str, object]:
    """Run ``code`` in a new interpreter; it prints one JSON object, returned here."""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_importing_the_package_imports_nothing_heavy():
    found = _fresh(
        "import json, sys; import har_datasets; "
        f"print(json.dumps({{'heavy': [m for m in {HEAVY!r} if m in sys.modules], "
        "'ours': sorted(m for m in sys.modules if m.startswith('har_datasets'))}))"
    )
    assert found["heavy"] == []
    assert found["ours"] == ["har_datasets", "har_datasets.core", "har_datasets.core.lazy"]


def test_every_exported_name_resolves_and_is_listed():
    for name in hd.__all__:
        assert getattr(hd, name) is not None, name
    assert set(hd.__all__) <= set(dir(hd))
    assert {"viz", "datasets", "core", "flows"} <= set(dir(hd))  # subpackages, loaded or not
    assert hd.Flow is hd.flows.Flow and hd.load is hd.datasets.registry.load and hd.Cache is hd.core.Cache


def test_names_load_on_first_use_and_unknown_names_raise():
    found = _fresh(
        "import json, sys; import har_datasets as hd; before = 'har_datasets.flows' in sys.modules; "
        "flow = hd.Flow; from har_datasets import HARDataset; "
        "print(json.dumps({'before': before, 'after': 'har_datasets.flows' in sys.modules, "
        "'cached': 'Flow' in vars(hd), 'version': hd.__version__}))"
    )
    assert found == {"before": False, "after": True, "cached": True, "version": hd.__version__}
    try:
        hd.no_such_name  # noqa: B018
    except AttributeError as exc:
        assert "no_such_name" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("an unknown name must raise AttributeError")


def test_logging_stays_disabled_until_enabled():
    probe = "exec(\"from loguru import logger\\nlogger.warning('probe message')\", {'__name__': 'har_datasets.probe'})"
    code = f"import har_datasets as hd\n{probe}\nhd.enable_logging('INFO')\n{probe}\nprint('{{}}')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stderr.count("probe message") == 1  # only after enable_logging
