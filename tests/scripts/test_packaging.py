"""The built package: what the wheel contains, and that it works without any extra."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
UV = shutil.which("uv")
pytestmark = pytest.mark.skipif(UV is None, reason="needs uv to build the wheel")


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    subprocess.run([str(UV), "build", "--wheel", "--out-dir", str(out), str(ROOT)], check=True, capture_output=True,
                   timeout=300)  # fmt: skip
    (path,) = out.glob("har_datasets-*.whl")
    return path


def test_wheel_contents(wheel):
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        metadata = z.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
        entry_points = z.read(next(n for n in names if n.endswith(".dist-info/entry_points.txt"))).decode()
    assert "har_datasets/py.typed" in names  # type checkers use the package's annotations
    assert "har_datasets/cli.py" in names
    assert "har_datasets/benchmark/cli.py" in names  # `har bench` ships with the package
    assert not any(n.startswith(("benchmark/", "demo/", "examples/", "tests/", "docs/")) for n in names)
    assert "Classifier: Typing :: Typed" in metadata
    for requirement in ("scikit-learn>=1.6", "pydantic>=2.11"):
        assert f"Requires-Dist: {requirement}" in metadata
    assert "har = har_datasets.cli:app" in entry_points


@pytest.mark.slow
def test_wheel_works_without_extras(wheel, tmp_path):
    venv = tmp_path / "venv"
    subprocess.run([str(UV), "venv", "-q", "--python", f"{sys.version_info.major}.{sys.version_info.minor}",
                    str(venv)], check=True, timeout=300)  # fmt: skip
    python = venv / "bin" / "python"
    subprocess.run([str(UV), "pip", "install", "-q", "--python", str(python), str(wheel)], check=True, timeout=600)
    code = """
import har_datasets as hd
print(hd.__version__)
try:
    import har_datasets.viz
except ImportError as e:
    print(e)
"""
    out = subprocess.run([str(python), "-c", code], check=True, capture_output=True, text=True, timeout=300).stdout
    assert "har-datasets[viz]" in out  # the missing extra is named
    help_text = subprocess.run([str(venv / "bin" / "har"), "--help"], check=True, capture_output=True, text=True,
                               timeout=300).stdout  # fmt: skip
    assert "clean" in help_text and "bench" in help_text
