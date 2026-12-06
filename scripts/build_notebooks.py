"""Build the tutorial notebooks from their sources in notebooks/src (pydantic-settings CLI).

Each source is a percent-format Python file (the format jupytext also reads): a line ``# %%`` starts a code cell and
``# %% [markdown]`` a markdown cell whose lines start with ``# ``. The sources are what to edit; the .ipynb files
are built from them, and ``--execute`` runs them to fill in their outputs.

Usage::

    uv run --group notebooks scripts/build_notebooks.py                          # rebuild every notebook
    uv run --group notebooks scripts/build_notebooks.py 10_alignment --execute   # rebuild and run one
    uv run --group notebooks scripts/build_notebooks.py --check                  # fail if any is out of date
    uv run --group notebooks scripts/build_notebooks.py 10_alignment --keep-outputs  # after editing only prose
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, CliPositionalArg, SettingsConfigDict

from har_datasets import enable_logging

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "notebooks" / "src"
NOTEBOOKS = ROOT / "notebooks"

type Cell = tuple[Literal["code", "markdown"], str]


def parse(text: str) -> list[Cell]:
    """The cells of a percent-format source, as (kind, source) pairs."""
    cells: list[tuple[Literal["code", "markdown"], list[str]]] = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            cells.append(("markdown" if "[markdown]" in line else "code", []))
        elif cells:
            cells[-1][1].append(line)
    out: list[Cell] = []
    for kind, lines in cells:
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        body = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines] if kind == "markdown" else lines
        out.append((kind, "\n".join(body)))
    return out


def notebook_cells(path: Path) -> list[Cell]:
    """The cells of a built notebook, as (kind, source) pairs (outputs ignored)."""
    nb = json.loads(path.read_text())
    return [(cell["cell_type"], "".join(cell["source"])) for cell in nb["cells"]]


def kept_outputs(path: Path, cells: list[Cell]) -> list[dict[str, Any]]:
    """The outputs of the code cells of the notebook at ``path``, in order, if their code is that of ``cells``.

    Raises:
        SystemExit: If there is no such notebook or a code cell differs (the outputs would not match the code).
    """
    if not path.exists():
        raise SystemExit(f"{path.name} does not exist yet: build it with --execute")
    old = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    new = [source for kind, source in cells if kind == "code"]
    if ["".join(c["source"]) for c in old] != new:
        raise SystemExit(f"The code of {path.stem} changed, so its outputs are stale: run it with --execute")
    return [{"outputs": c["outputs"], "execution_count": c["execution_count"]} for c in old]


def build(name: str, *, execute: bool = False, keep_outputs: bool = False) -> Path:
    """Write notebooks/<name>.ipynb from notebooks/src/<name>.py (run it too if ``execute``) and return its path.

    With ``keep_outputs``, the outputs of the existing notebook are kept instead (for edits to markdown only).
    """
    nbformat: Any = importlib.import_module("nbformat")  # the notebooks dependency group
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    path = NOTEBOOKS / f"{name}.ipynb"
    cells = parse((SOURCES / f"{name}.py").read_text())
    outputs = iter(kept_outputs(path, cells)) if keep_outputs else None
    for i, (kind, source) in enumerate(cells):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "markdown" else nbformat.v4.new_code_cell(source)
        cell.id = f"cell-{i:02d}"
        if outputs is not None and kind == "code":
            kept = next(outputs)
            cell.outputs = nbformat.from_dict(kept["outputs"])
            cell.execution_count = kept["execution_count"]
        nb.cells.append(cell)
    nbformat.validate(nb)
    if execute:
        nbclient: Any = importlib.import_module("nbclient")
        nbclient.NotebookClient(nb, record_timing=False, resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
    nbformat.write(nb, path)
    return path


class BuildNotebooks(BaseSettings):
    """Build the tutorial notebooks from notebooks/src (and optionally run them)."""

    model_config = SettingsConfigDict(cli_parse_args=True, cli_kebab_case=True, cli_implicit_flags=True)

    names: CliPositionalArg[list[str]] = Field(
        default_factory=list, description="Notebooks to build, without extension (default: all)"
    )
    execute: bool = Field(False, description="Run each notebook after building it and save its outputs")
    check: bool = Field(False, description="Fail if a notebook's cells differ from its source; writes nothing")
    keep_outputs: bool = Field(
        False, description="Keep each notebook's outputs instead of running it (only markdown may have changed)"
    )

    def cli_cmd(self) -> None:
        """Build, run or check the notebooks."""
        enable_logging("INFO", also=["__main__"])
        names = self.names or sorted(p.stem for p in SOURCES.glob("*.py"))
        if missing := [n for n in names if not (SOURCES / f"{n}.py").exists()]:
            raise SystemExit(f"No source in notebooks/src for: {', '.join(missing)}")
        if self.check:
            stale = [
                n for n in names if notebook_cells(NOTEBOOKS / f"{n}.ipynb") != parse((SOURCES / f"{n}.py").read_text())
            ]
            if stale:
                raise SystemExit(f"Out of date: {', '.join(stale)}. Rebuild them with `make notebooks NB=<name>`.")
            logger.success("Every notebook matches its source")
            return
        if self.execute and self.keep_outputs:
            raise SystemExit("--execute and --keep-outputs exclude each other")
        for name in names:
            logger.info("{} {}", "running" if self.execute else "building", name)
            build(name, execute=self.execute, keep_outputs=self.keep_outputs)


if __name__ == "__main__":
    CliApp.run(BuildNotebooks)
