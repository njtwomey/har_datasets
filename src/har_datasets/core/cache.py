"""Content-addressed caching of flow results.

Every dataset loaded from the registry carries a ``fingerprint`` derived from its name, builder version and
pinned file hashes. Applying a declarative step derives the child's fingerprint as
``derive(parent, step) = hash(parent | step JSON)``, so the key of any intermediate result depends only on how
it was produced (a Merkle chain), not on when or by which flow. Consequences:

* two flows sharing a prefix of steps share the keys of that prefix, so the second resumes from the longest
  cached prefix instead of recomputing it;
* equal configurations hash equally (pydantic dumps defaults too, so ``Resample(fs=50)`` written two ways
  is the same step);
* windows and feature matrices extend the same chain (``derive(steps_key, window)``,
  ``derive(windows_key, feature_set)``);
* with ``Cache(models=True)``, fitted models extend it too: ``derive(data_key, model spec + training subjects)``,
  so an identical fit on identical data and the same fold is loaded instead of repeated (see
  :mod:`har_datasets.core.persistence`).

Results of ad-hoc code (calling ``ds.select(...)`` directly, say) carry no fingerprint and are never
cached, so a stale hit cannot happen. Bump :data:`CACHE_VERSION` when a transform's semantics change.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, JsonValue

from har_datasets.core.config import cache_dir
from har_datasets.core.dataset import HARDataset
from har_datasets.core.persistence import MANIFEST, load_model, save_model
from har_datasets.core.types import FloatArray
from har_datasets.core.windows import Windows
from har_datasets.logging import logger

#: mixed into every key; bump to invalidate all caches when transform semantics change
CACHE_VERSION = "1"

type Persist = Literal["none", "windows", "all"]
type Features = tuple[FloatArray, list[str]]
type _Entry = HARDataset | Windows | Features


def _nbytes(value: _Entry) -> int:
    """Memory held by a cached result (its arrays)."""
    if isinstance(value, HARDataset):
        return sum(s.data.nbytes + s.labels.nbytes + sum(t.nbytes for t in s.tasks.values()) for s in value.sessions)
    if isinstance(value, Windows):
        views = sum(v.X.nbytes for v in value.views.values())
        return int(value.X.nbytes + views + value.y.nbytes + sum(t.y.nbytes for t in value.tasks.values()))
    return int(value[0].nbytes)


def derive(parent: str, spec: BaseModel | str) -> str:
    """Fingerprint of the result of applying ``spec`` to something with fingerprint ``parent``.

    Args:
        parent: The input's fingerprint.
        spec: A pydantic model (hashed by its canonical JSON) or a string.

    Returns:
        A 20-character hex digest.

    Example:
        >>> derive("abc", "x") == derive("abc", "x") != derive("abd", "x")
        True
    """
    payload = spec if isinstance(spec, str) else spec.model_dump_json()
    return hashlib.sha256(f"{CACHE_VERSION}|{parent}|{payload}".encode()).hexdigest()[:20]


class Cache:
    """Two-level cache of datasets, windows and feature matrices: an in-memory LRU plus an on-disk store.

    Args:
        directory: On-disk location; defaults to ``<HAR_DATA_HOME>/cache/flows``.
        persist: What is written to disk: ``"windows"`` (windows and features, the default; intermediate
            datasets are large and usually quick to recompute), ``"all"`` (every intermediate dataset too) or
            ``"none"`` (memory only).
        memory_items: Number of results kept in memory (0 disables the memory level).
        memory_bytes: Most bytes the memory level holds (None: no limit). The least recently used results go first;
            a result larger than this is never held in memory.
        models: Also store fitted models (on disk, under ``models/``), and reuse them for identical fits.
    """

    def __init__(
        self,
        directory: str | Path | None = None,
        persist: Persist = "windows",
        memory_items: int = 4,
        models: bool = False,
        memory_bytes: int | None = 2 * 2**30,
    ) -> None:
        self.directory = Path(directory) if directory is not None else cache_dir() / "flows"
        self.persist = persist
        self.memory_items = memory_items
        self.memory_bytes = memory_bytes
        self.models = models
        self.hits = 0
        self.misses = 0
        self._memory: OrderedDict[str, _Entry] = OrderedDict()
        self._sizes: dict[str, int] = {}

    def __repr__(self) -> str:
        return (
            f"Cache({str(self.directory)!r}, persist={self.persist!r}, hits={self.hits}, misses={self.misses}, "
            f"in_memory={len(self._memory)}, memory_mb={sum(self._sizes.values()) / 2**20:.0f})"
        )

    # ------------------------------------------------------------------ memory level

    def _remember(self, key: str, value: _Entry) -> None:
        size = _nbytes(value)
        if self.memory_items <= 0 or (self.memory_bytes is not None and size > self.memory_bytes):
            return
        self._memory[key] = value
        self._sizes[key] = size
        self._memory.move_to_end(key)
        while len(self._memory) > self.memory_items or (
            self.memory_bytes is not None and sum(self._sizes.values()) > self.memory_bytes
        ):
            old, _ = self._memory.popitem(last=False)
            self._sizes.pop(old, None)

    def _recall(self, key: str) -> _Entry | None:
        value = self._memory.get(key)
        if value is not None:
            self._memory.move_to_end(key)
        return value

    def _count(self, kind: str, key: str, hit: bool) -> None:
        if hit:
            self.hits += 1
            logger.debug("cache hit: {} {}", kind, key)
        else:
            self.misses += 1

    # ------------------------------------------------------------------ datasets

    def get_dataset(self, key: str) -> HARDataset | None:
        """The dataset with fingerprint ``key``, or None."""
        value = self._recall(f"ds:{key}")
        if not isinstance(value, HARDataset):
            path = self.directory / "datasets" / key
            value = HARDataset.load(path) if (path / "dataset.json").exists() else None
            if value is not None:
                self._remember(f"ds:{key}", value)
        self._count("dataset", key, value is not None)
        return value

    def put_dataset(self, ds: HARDataset) -> None:
        """Store a fingerprinted dataset (no-op without a fingerprint)."""
        if ds.fingerprint is None:
            return
        self._remember(f"ds:{ds.fingerprint}", ds)
        if self.persist == "all":
            ds.save(self.directory / "datasets" / ds.fingerprint)

    # ------------------------------------------------------------------ windows

    def get_windows(self, key: str) -> Windows | None:
        """The windows with fingerprint ``key``, or None."""
        value = self._recall(f"w:{key}")
        if not isinstance(value, Windows):
            path = self.directory / "windows" / f"{key}.npz"
            value = Windows.load(path) if path.exists() else None
            if value is not None:
                self._remember(f"w:{key}", value)
        self._count("windows", key, value is not None)
        return value

    def put_windows(self, windows: Windows) -> None:
        """Store fingerprinted windows (no-op without a fingerprint)."""
        if windows.fingerprint is None:
            return
        self._remember(f"w:{windows.fingerprint}", windows)
        if self.persist != "none":
            windows.save(self.directory / "windows" / f"{windows.fingerprint}.npz")

    # ------------------------------------------------------------------ features

    def get_features(self, key: str) -> Features | None:
        """The ``(matrix, feature names)`` stored under ``key``, or None."""
        value = self._recall(f"f:{key}")
        if not isinstance(value, tuple):
            path = self.directory / "features" / f"{key}.npz"
            value = None
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    value = (z["F"], [str(n) for n in z["names"]])
                self._remember(f"f:{key}", value)
        self._count("features", key, value is not None)
        return value

    def put_features(self, key: str, F: FloatArray, names: list[str]) -> None:
        """Store a feature matrix and its column names."""
        self._remember(f"f:{key}", (F, names))
        if self.persist != "none":
            path = self.directory / "features" / f"{key}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, F=F, names=np.array(names, dtype=str))
            tmp.replace(path)

    # ------------------------------------------------------------------ models

    def model_path(self, key: str) -> Path:
        """Directory of the model stored under ``key``."""
        return self.directory / "models" / key

    def get_model(self, key: str) -> object | None:
        """The fitted model stored under ``key``, or None (always None unless ``models=True``)."""
        path = self.model_path(key)
        model = None
        if self.models and (path / MANIFEST).exists():
            try:
                model = load_model(path)
            except Exception as exc:
                logger.warning("Ignoring unreadable cached model {}: {!r}", key, exc)
        self._count("model", key, model is not None)
        return model

    def put_model(self, key: str, model: object, meta: dict[str, JsonValue] | None = None) -> Path | None:
        """Store a fitted model (no-op unless ``models=True``)."""
        if not self.models:
            return None
        return save_model(model, self.model_path(key), meta)

    def clear(self, disk: bool = False) -> None:
        """Forget everything in memory, and on disk too if ``disk``."""
        self._memory.clear()
        self._sizes.clear()
        if disk and self.directory.exists():
            import shutil

            shutil.rmtree(self.directory)
