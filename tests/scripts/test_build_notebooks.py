"""scripts/build_notebooks.py: parsing sources and keeping outputs for prose-only edits."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "scripts" / "build_notebooks.py")
assert _spec is not None and _spec.loader is not None
build_notebooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_notebooks)

SOURCE = """# %% [markdown]
# # Title
#
# Some prose.

# %%
x = 1
x

# %% [markdown]
# More prose.

# %%
print(x + 1)
"""


def test_parse_splits_cells_and_strips_markdown_comments():
    assert build_notebooks.parse(SOURCE) == [
        ("markdown", "# Title\n\nSome prose."),
        ("code", "x = 1\nx"),
        ("markdown", "More prose."),
        ("code", "print(x + 1)"),
    ]


def _notebook(path: Path, code: list[str]) -> None:
    cells = [
        {
            "cell_type": "code",
            "source": source,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": str(i)}],
            "execution_count": i + 1,
            "metadata": {},
        }
        for i, source in enumerate(code)
    ]
    path.write_text(json.dumps({"cells": cells}))


def test_kept_outputs_follow_the_code_cells(tmp_path):
    path = tmp_path / "nb.ipynb"
    _notebook(path, ["x = 1\nx", "print(x + 1)"])
    kept = build_notebooks.kept_outputs(path, build_notebooks.parse(SOURCE.replace("Some prose.", "Other prose.")))
    assert [k["execution_count"] for k in kept] == [1, 2]
    assert [k["outputs"][0]["text"] for k in kept] == ["0", "1"]


def test_kept_outputs_refuse_changed_code_or_a_missing_notebook(tmp_path):
    path = tmp_path / "nb.ipynb"
    with pytest.raises(SystemExit, match="does not exist"):
        build_notebooks.kept_outputs(path, build_notebooks.parse(SOURCE))
    _notebook(path, ["x = 2\nx", "print(x + 1)"])
    with pytest.raises(SystemExit, match="code of nb changed"):
        build_notebooks.kept_outputs(path, build_notebooks.parse(SOURCE))
