from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import har_datasets as hd
from har_datasets.core import fingerprint as fingerprint_module
from har_datasets.core.fingerprint import (
    CACHE_VERSION,
    PACKAGE_VERSION,
    canonical_json,
    derive,
    json_floats,
    non_finite_as_string,
)
from har_datasets.flows import AddMagnitude, Relabel, Select, Window

CORE = Path(fingerprint_module.__file__).parent


def _imports(path: Path) -> set[str]:
    """Every module a file imports when it runs, at any depth (function-level imports too, not TYPE_CHECKING ones)."""
    names: set[str] = set()
    todo: list[ast.AST] = [ast.parse(path.read_text())]
    while todo:
        node = todo.pop()
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            todo.extend(node.orelse)
            continue
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
        todo.extend(ast.iter_child_nodes(node))
    return names


def test_fingerprint_depends_on_nothing_but_the_standard_library():
    imported = {name.split(".")[0] for name in _imports(CORE / "fingerprint.py")}  # pydantic is for type checking only
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}


def test_core_modules_import_each_other_without_a_cycle():
    """The data model, the fingerprints and the cache form layers: no core module imports one that imports it."""
    modules = {p.stem: p for p in CORE.glob("*.py") if p.stem != "__init__"}
    graph = {
        name: {m.removeprefix("har_datasets.core.") for m in _imports(path) if m.startswith("har_datasets.core.")}
        for name, path in modules.items()
    }
    seen: dict[str, str] = {}

    def visit(name: str, path: tuple[str, ...]) -> None:
        if seen.get(name) == "done":
            return
        assert seen.get(name) != "open", f"import cycle: {' -> '.join((*path, name))}"
        seen[name] = "open"
        for dep in sorted(graph.get(name, ())):
            visit(dep, (*path, name))
        seen[name] = "done"

    for name in graph:
        visit(name, ())
    assert "cache" not in graph["windows"] | graph["dataset"]  # they derive keys from fingerprint, not the cache


def test_keys_mix_in_the_package_and_cache_versions(monkeypatch):
    key = derive("root", "x")
    assert CACHE_VERSION == "2" and hd.__version__ == PACKAGE_VERSION
    monkeypatch.setattr(fingerprint_module, "PACKAGE_VERSION", "99.0")
    assert derive("root", "x") != key  # a new release never reuses old results
    monkeypatch.setattr(fingerprint_module, "CACHE_VERSION", "3")
    assert len({key, derive("root", "x")}) == 2


def test_equivalent_steps_share_a_key():
    same = [
        (Select(modalities=["gyro", "acc"]), Select(modalities=["acc", "gyro"])),
        (Relabel(mapping={"walking": "a", "running": "b"}), Relabel(mapping={"running": "b", "walking": "a"})),
        (Relabel(classes=["walking", "running"]), Relabel(classes=["running", "walking"])),
        (Window(size=2.0, step=None), Window(size=2.0, step=2.0)),
        (AddMagnitude(order=float("inf")), AddMagnitude(order="inf")),
    ]
    for a, b in same:
        assert derive("r", a) == derive("r", b), (a, b)
        assert canonical_json(a) == canonical_json(b)
    # the order of explicit channels is the order of the output, so it matters
    assert derive("r", Select(channels=["a.acc.x", "a.acc.y"])) != derive("r", Select(channels=["a.acc.y", "a.acc.x"]))
    # what users see is unchanged: only the key is canonical
    assert json.loads(Select(modalities=["gyro", "acc"]).model_dump_json())["modalities"] == ["gyro", "acc"]


def test_non_finite_floats_are_written_as_strings():
    nested = {"a": float("nan"), "b": [1.0, float("-inf")], "c": {"d": float("inf")}, "e": "x", "f": None}
    assert json_floats(nested) == {"a": "NaN", "b": [1.0, "-Infinity"], "c": {"d": "Infinity"}, "e": "x", "f": None}
    assert non_finite_as_string(2.5) == 2.5
