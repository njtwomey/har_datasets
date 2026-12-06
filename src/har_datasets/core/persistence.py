"""Saving and loading fitted models: one directory per model, with a manifest.

The protocol is deliberately small. A model whose class defines ``save(directory)`` and a classmethod
``load(directory)`` (:class:`Persistable`) is stored with those, so frameworks can write native checkpoints;
anything else (every scikit-learn estimator, pipelines, searches, the Lightning adapter) is pickled with joblib.
``model.json`` records which, the class, library versions and free-form metadata (what it was trained on)::

    save_model(fitted, "models/rf_fold0", meta={"train_subjects": ["1", "2"]})
    model = load_model("models/rf_fold0")

Loading a pickle runs code: only load models that you (or your own cache) wrote.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol, Self, runtime_checkable

import joblib
from pydantic import JsonValue

from har_datasets.core.component import import_target, target_path

MANIFEST = "model.json"
_PICKLE = "model.joblib"


@runtime_checkable
class Persistable(Protocol):
    """A model that saves itself into a directory and loads back from one."""

    def save(self, directory: Path) -> object:
        """Write the model's files into ``directory`` (which exists and is empty)."""
        ...

    @classmethod
    def load(cls, directory: Path) -> Self:
        """Read a model written by :meth:`save`."""
        ...


def _versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in ("har-datasets", "numpy", "scikit-learn", "torch", "lightning"):
        if pkg in ("torch", "lightning") and pkg not in sys.modules:
            continue
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:  # pragma: no cover - editable or vendored installs
            continue
    return out


def save_model(model: object, directory: str | Path, meta: Mapping[str, JsonValue] | None = None) -> Path:
    """Write a fitted model into ``directory`` (replacing it; written to a temporary directory first).

    Args:
        model: The fitted model.
        directory: Target directory.
        meta: Free-form JSON metadata stored in the manifest (training subjects, data fingerprint, ...).

    Returns:
        The directory.
    """
    directory = Path(directory)
    tmp = directory.with_name(directory.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if isinstance(model, Persistable) and not isinstance(model, type):
        model.save(tmp)
        fmt = "native"
    else:
        joblib.dump(model, tmp / _PICKLE)
        fmt = "joblib"
    manifest = {
        "format": fmt,
        "class": target_path(type(model)),
        "saved": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": _versions(),
        "meta": dict(meta or {}),
    }
    (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2))
    shutil.rmtree(directory, ignore_errors=True)
    tmp.replace(directory)
    return directory


def read_manifest(directory: str | Path) -> dict[str, JsonValue]:
    """The manifest of a saved model."""
    data: dict[str, JsonValue] = json.loads((Path(directory) / MANIFEST).read_text())
    return data


def load_model(directory: str | Path) -> object:
    """Load a model written by :func:`save_model`.

    Raises:
        FileNotFoundError: If there is no saved model there.
    """
    directory = Path(directory)
    manifest = read_manifest(directory)
    if manifest.get("format") == "native":
        cls = import_target(str(manifest["class"]))
        load = getattr(cls, "load", None)
        if load is None:
            raise TypeError(f"{manifest['class']} has no load() classmethod")
        return load(directory)
    return joblib.load(directory / _PICKLE)
