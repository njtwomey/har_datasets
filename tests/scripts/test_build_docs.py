from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from pydantic_settings import CliApp

import har_datasets as hd
from har_datasets.core import vocabulary
from har_datasets.datasets.registry import _REGISTRY

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "build_docs.py"


@pytest.fixture(scope="module")
def build_docs() -> Iterator[ModuleType]:
    """The script, imported as a module (running it in-process is about a second faster than a subprocess)."""
    spec = importlib.util.spec_from_file_location("build_docs", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # so pydantic can resolve the script's postponed annotations
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


def test_check_says_what_is_stale(tmp_path, build_docs, monkeypatch):
    monkeypatch.delitem(_REGISTRY, "synthetic")  # the catalogue as the script sees it, without the tests' dataset
    readme = tmp_path / "README.md"
    shutil.copy(ROOT / "README.md", readme)
    docs = tmp_path / "docs"
    paths = ["--docs-dir", str(docs), "--readme", str(readme)]
    CliApp.run(build_docs.BuildDocs, cli_args=paths)
    assert {p.name for p in docs.iterdir()} == {"datasets.md", "activities.md"}
    CliApp.run(build_docs.BuildDocs, cli_args=[*paths, "--check"])  # up to date: no exit

    text = readme.read_text()
    readme.write_text(text.replace("| [`uci_har`]", "| [`uci_har_old`]"))  # a stale dataset table
    with pytest.raises(SystemExit, match=f"Out of date: {re.escape(str(readme))}\\. .*make docs"):
        CliApp.run(build_docs.BuildDocs, cli_args=[*paths, "--check"])
    # the script itself, as CI runs it: a stale page is a failing exit status and a message on stderr
    stale = subprocess.run([sys.executable, str(SCRIPT), *paths, "--check"], capture_output=True, text=True,
                           timeout=120, check=False)  # fmt: skip
    assert stale.returncode == 1
    assert f"Out of date: {readme}. Regenerate them with `make docs`" in stale.stderr  # the README only


def test_tasks_show_in_the_table_and_the_activity_vocabulary(build_docs):
    infos = [hd.get_info("opportunity"), hd.get_info("uci_har")]
    rows = build_docs.summary_table(infos).splitlines()
    assert rows[0].endswith("| Other tasks |") and rows[-1].endswith("| - |")
    assert "| 4 | gestures (17), high_level (5), " in rows[2]
    page = build_docs.activities_page(infos)
    assert "| open_fridge | opportunity (task `gestures`) |" in page  # a task whose classes are activities
    assert "| standing | opportunity, uci_har |" in page


def test_readme_registration_example_runs(monkeypatch):
    """The README's custom modality and site example works next to every dataset's own registrations."""
    monkeypatch.setattr(vocabulary, "_REGISTERED", dict(vocabulary._REGISTERED))
    monkeypatch.setattr(vocabulary, "_REGISTERED_SITES", dict(vocabulary._REGISTERED_SITES))
    hd.list_datasets()  # imports the catalogue, which registers its own modalities and sites
    calls = re.findall(r"`(hd\.register_(?:modality|site)\(.*?\))`", (ROOT / "README.md").read_text())
    assert len(calls) == 2
    for call in calls:
        eval(call, {"hd": hd})
    with pytest.raises(ValueError, match="already registered"):  # the README must not reuse a dataset's name
        hd.register_modality("pir", "1", kind="binary", description="something else")
