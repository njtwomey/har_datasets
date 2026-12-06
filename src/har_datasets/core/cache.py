"""Content-addressed caching of flow results, feature matrices and fitted models.

Every entry is stored under its fingerprint (see :mod:`har_datasets.core.fingerprint` for how keys are derived),
in an in-memory LRU and on disk. On disk each kind of entry has a sub-directory of the cache directory:

* ``datasets/<key>/`` (``data.parquet`` and ``dataset.json``, see :meth:`HARDataset.save <.HARDataset.save>`);
* ``windows/<key>.npz`` (see :meth:`Windows.save <.Windows.save>`);
* ``features/<key>.npz`` (arrays ``F``, float32, and ``names``);
* ``models/<key>/`` (``model.json`` and the model's files, see :mod:`har_datasets.core.persistence`).

One store serves every kind: a :class:`Codec` says how a kind is named, read, written and sized, and the store does
the rest (the memory level, hits and misses, damaged entries, usage and pruning).

The disk store is safe to share between processes: entries are written in one piece (see :mod:`har_datasets.core.io`),
an entry that cannot be read (interrupted, corrupted) counts as a miss and is deleted, and every hit marks the entry as
used, so :meth:`Cache.prune` can drop what has not been used for a while (:meth:`Cache.usage` shows what is stored).
"""

from __future__ import annotations

import contextlib
import os
import time
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
from pydantic import JsonValue

from har_datasets.core.config import cache_dir
from har_datasets.core.dataset import HARDataset, _frozen
from har_datasets.core.io import atomic_write, remove
from har_datasets.core.persistence import MANIFEST, load_model, save_model
from har_datasets.core.types import Float32Array
from har_datasets.core.windows import Windows
from har_datasets.logging import logger

#: what a damaged entry raises when read: such an entry is a miss, and is deleted
_UNREADABLE = (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile)

type Persist = Literal["none", "windows", "all"]
type Features = tuple[Float32Array, list[str]]
#: a fitted model and the metadata stored with it (see :func:`~har_datasets.core.persistence.save_model`)
type _Model = tuple[object, dict[str, JsonValue] | None]
type Kind = Literal["datasets", "windows", "features", "models"]


@dataclass(frozen=True)
class Codec[T]:
    """How one kind of cache entry is stored on disk.

    Attributes:
        kind: Sub-directory of the cache directory, and the kind's name in :meth:`Cache.entries`.
        suffix: Appended to the key to name the entry (``""`` for an entry that is a directory).
        read: Load an entry (raising one of ``unreadable`` if it is damaged).
        write: Store an entry, in one piece; returns where it went.
        nbytes: Memory held by a value (None: values of this kind are not kept in memory).
        marker: The file inside a directory entry that is written last: the entry is complete once it exists (None:
            the entry itself).
        unreadable: What reading a damaged entry raises: such an entry is a miss, and is deleted.
    """

    kind: Kind
    suffix: str
    read: Callable[[Path], T]
    write: Callable[[Path, T], Path]
    nbytes: Callable[[T], int] | None
    marker: str | None = None
    unreadable: tuple[type[BaseException], ...] = _UNREADABLE

    def path(self, directory: Path, key: str) -> Path:
        """Where the entry ``key`` lives under the cache directory ``directory``."""
        return directory / self.kind / f"{key}{self.suffix}"

    def key(self, path: Path) -> str:
        """The key of the entry at ``path``."""
        return path.name.removesuffix(self.suffix) if self.suffix else path.name

    def exists(self, path: Path) -> bool:
        """Whether a complete entry is at ``path``."""
        return (path / self.marker if self.marker is not None else path).exists()


def _dataset_bytes(ds: HARDataset) -> int:
    return sum(s.data.nbytes + s.labels.nbytes + sum(t.nbytes for t in s.tasks.values()) for s in ds.sessions)


def _windows_bytes(w: Windows) -> int:
    views = sum(v.X.nbytes for v in w.views.values())
    return int(w.X.nbytes + views + w.y.nbytes + sum(t.y.nbytes for t in w.tasks.values()))


def _save_dataset(path: Path, ds: HARDataset) -> Path:
    return ds.save(path)


def _save_windows(path: Path, w: Windows) -> Path:
    return w.save(path)


def _load_features(path: Path) -> Features:
    with path.open("rb") as f, np.load(f, allow_pickle=False) as z:  # closed even if it is not a valid archive
        F = _frozen(np.asarray(z["F"], dtype=np.float32))
        names = [str(n) for n in z["names"]]
    if F.ndim != 2 or F.shape[1] != len(names):
        raise ValueError(f"Feature matrix {F.shape} does not match its {len(names)} names")
    return F, names


def _save_features(path: Path, value: Features) -> Path:
    F, names = value
    with atomic_write(path) as f:
        np.savez(f, F=F, names=np.array(names, dtype=str))
    return path


def _load_model(path: Path) -> _Model:
    return load_model(path), None


def _save_model(path: Path, value: _Model) -> Path:
    model, meta = value
    return save_model(model, path, meta)


DATASETS = Codec[HARDataset]("datasets", "", HARDataset.load, _save_dataset, _dataset_bytes, marker="dataset.json")
WINDOWS = Codec[Windows]("windows", ".npz", Windows.load, _save_windows, _windows_bytes)
FEATURES = Codec[Features]("features", ".npz", _load_features, _save_features, lambda v: int(v[0].nbytes))
#: unpickling can raise anything, so any error makes a stored model a miss
MODELS = Codec[_Model]("models", "", _load_model, _save_model, None, marker=MANIFEST, unreadable=(Exception,))
#: every kind of entry, by sub-directory
CODECS: dict[Kind, Codec[HARDataset] | Codec[Windows] | Codec[Features] | Codec[_Model]] = {
    "datasets": DATASETS,
    "windows": WINDOWS,
    "features": FEATURES,
    "models": MODELS,
}
#: the kinds of entries on disk, in the order :meth:`Cache.usage` lists them
KINDS: tuple[Kind, ...] = tuple(CODECS)


class Cache:
    """Two-level cache of datasets, windows and feature matrices: an in-memory LRU plus an on-disk store.

    Results are shared between hits, and their arrays are read-only, so editing one in place cannot change what later
    hits return. Feature matrices are stored as float32 (as are the matrices :meth:`put_features` returns), which
    halves their size on disk; the relative error is about 6e-8.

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
        self._memory: OrderedDict[tuple[Kind, str], object] = OrderedDict()
        self._sizes: dict[tuple[Kind, str], int] = {}

    def __repr__(self) -> str:
        return (
            f"Cache({str(self.directory)!r}, persist={self.persist!r}, hits={self.hits}, misses={self.misses}, "
            f"in_memory={len(self._memory)}, memory_mb={sum(self._sizes.values()) / 2**20:.0f})"
        )

    # ------------------------------------------------------------------ the store

    def _get[T](self, codec: Codec[T], key: str) -> T | None:
        """The entry ``key`` of a kind: from memory, else from disk (then remembered), else None.

        A hit marks the entry on disk as used; an entry on disk that cannot be read is logged, deleted and a miss.
        """
        path = codec.path(self.directory, key)
        value = cast("T | None", self._memory.get((codec.kind, key)))
        if value is not None:
            self._memory.move_to_end((codec.kind, key))
            _touch(path)
        elif codec.exists(path):
            try:
                value = codec.read(path)
            except codec.unreadable as exc:
                logger.warning("Dropping unreadable cached {} {}: {!r}", codec.kind, path.name, exc)
                remove(path)
            else:
                _touch(path)
                self._remember(codec, key, value)
        if value is not None:
            self.hits += 1
            logger.debug("cache hit: {} {}", codec.kind, key)
        else:
            self.misses += 1
        return value

    def _put[T](self, codec: Codec[T], key: str, value: T, persist: bool) -> Path | None:
        """Store an entry of a kind: in memory (for kinds held there), and on disk if ``persist``."""
        self._remember(codec, key, value)
        return codec.write(codec.path(self.directory, key), value) if persist else None

    def _remember[T](self, codec: Codec[T], key: str, value: T) -> None:
        """Hold a value in memory (if its kind is held there and it fits), dropping the least recently used."""
        if codec.nbytes is None or self.memory_items <= 0:
            return
        size = codec.nbytes(value)
        if self.memory_bytes is not None and size > self.memory_bytes:
            return
        self._memory[(codec.kind, key)] = value
        self._sizes[(codec.kind, key)] = size
        self._memory.move_to_end((codec.kind, key))
        while len(self._memory) > self.memory_items or (
            self.memory_bytes is not None and sum(self._sizes.values()) > self.memory_bytes
        ):
            old, _ = self._memory.popitem(last=False)
            self._sizes.pop(old, None)

    def _forget(self, kind: Kind, key: str) -> None:
        """Drop an entry from the memory level."""
        self._memory.pop((kind, key), None)
        self._sizes.pop((kind, key), None)

    # ------------------------------------------------------------------ datasets

    def get_dataset(self, key: str) -> HARDataset | None:
        """The dataset with fingerprint ``key``, or None."""
        return self._get(DATASETS, key)

    def put_dataset(self, ds: HARDataset) -> None:
        """Store a fingerprinted dataset (no-op without a fingerprint); on disk only with ``persist="all"``."""
        if ds.fingerprint is not None:
            self._put(DATASETS, ds.fingerprint, ds, self.persist == "all")

    # ------------------------------------------------------------------ windows

    def get_windows(self, key: str) -> Windows | None:
        """The windows with fingerprint ``key``, or None."""
        return self._get(WINDOWS, key)

    def put_windows(self, windows: Windows) -> None:
        """Store fingerprinted windows (no-op without a fingerprint)."""
        if windows.fingerprint is not None:
            self._put(WINDOWS, windows.fingerprint, windows, self.persist != "none")

    # ------------------------------------------------------------------ features

    def get_features(self, key: str) -> Features | None:
        """The ``(matrix, feature names)`` stored under ``key`` (a read-only float32 matrix), or None."""
        return self._get(FEATURES, key)

    def put_features(self, key: str, F: np.ndarray, names: list[str]) -> Features:
        """Store a feature matrix and its column names.

        Returns:
            What later hits return: the matrix as a read-only float32 array, and the names. Use it in place of ``F``
            so that a computed result and a cached one are identical.

        Raises:
            ValueError: If the matrix does not have one column per name.
        """
        F32 = _frozen(np.asarray(F, dtype=np.float32))
        if F32.ndim != 2 or F32.shape[1] != len(names):
            raise ValueError(f"A feature matrix {F32.shape} needs one column per name ({len(names)} names)")
        value: Features = (F32, list(names))
        self._put(FEATURES, key, value, self.persist != "none")
        return value

    # ------------------------------------------------------------------ models

    def model_path(self, key: str) -> Path:
        """Directory of the model stored under ``key``."""
        return MODELS.path(self.directory, key)

    def get_model(self, key: str) -> object | None:
        """The fitted model stored under ``key``, or None (always None unless ``models=True``).

        A model that cannot be loaded is a miss and is deleted (it is refitted and stored again).
        """
        if not self.models:
            self.misses += 1
            return None
        stored = self._get(MODELS, key)
        return stored[0] if stored is not None else None

    def put_model(self, key: str, model: object, meta: dict[str, JsonValue] | None = None) -> Path | None:
        """Store a fitted model (no-op unless ``models=True``)."""
        return self._put(MODELS, key, (model, meta), True) if self.models else None

    def clear(self, disk: bool = False) -> None:
        """Forget everything in memory, and on disk too if ``disk``."""
        self._memory.clear()
        self._sizes.clear()
        if disk and self.directory.exists():
            remove(self.directory)

    # ------------------------------------------------------------------ disk usage

    def entries(self) -> pd.DataFrame:
        """Every entry on disk: one row each with ``kind``, ``key``, ``bytes`` and ``last_used`` (a timestamp).

        An entry is marked as used when it is written and on every hit, from any process.
        """
        rows = []
        for kind, codec in CODECS.items():
            folder = self.directory / kind
            if not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.name.startswith("."):  # a write in progress (or one interrupted)
                    continue
                try:
                    size, used = _size(path), path.stat().st_mtime
                except FileNotFoundError:  # deleted meanwhile
                    continue
                rows.append(
                    {"kind": kind, "key": codec.key(path), "bytes": size, "last_used": pd.Timestamp(used, unit="s")}
                )
        return pd.DataFrame(rows, columns=["kind", "key", "bytes", "last_used"])

    def usage(self) -> pd.DataFrame:
        """What the disk store holds per kind of entry: ``entries``, ``bytes``, ``mb`` and the ``last_used`` one.

        Example::

            cache.usage()
            #           entries        bytes      mb           last_used
            # windows        92  10737418240  10240.0 2026-12-06 10:31:02
            # features       80   9771050598   9318.4 2026-12-06 10:30:58
        """
        df = self.entries()
        out = df.groupby("kind").agg(entries=("key", "size"), bytes=("bytes", "sum"), last_used=("last_used", "max"))
        out = out.reindex([k for k in KINDS if k in out.index])
        out.insert(2, "mb", out["bytes"] / 2**20)
        return out

    def prune(self, max_bytes: int | None = None, unused_for: timedelta | float | None = None) -> int:
        """Delete disk entries: those not used for ``unused_for``, then the least recently used beyond ``max_bytes``.

        Args:
            max_bytes: Keep at most this many bytes on disk (None: no limit).
            unused_for: Delete entries not used for this long (a timedelta, or seconds; None: keep them).

        Returns:
            The number of bytes freed.

        Example::

            cache.prune(unused_for=timedelta(days=30), max_bytes=20 * 2**30)
        """
        df = self.entries().sort_values("last_used", ascending=False)
        drop = np.zeros(len(df), dtype=bool)
        if unused_for is not None:
            seconds = unused_for.total_seconds() if isinstance(unused_for, timedelta) else float(unused_for)
            drop |= (df["last_used"] < pd.Timestamp(time.time() - seconds, unit="s")).to_numpy()
        if max_bytes is not None:
            kept = np.cumsum(np.where(drop, 0, df["bytes"].to_numpy()))
            drop |= kept > max_bytes
        freed = 0
        gone = df[drop]
        for kind, key, size in zip(gone["kind"].tolist(), gone["key"].tolist(), gone["bytes"].tolist(), strict=True):
            remove(CODECS[kind].path(self.directory, key))
            self._forget(kind, key)
            freed += int(size)
        if freed:
            logger.info("Cache pruned: {} entries, {:.1f} MB", int(drop.sum()), freed / 2**20)
        return freed


def _touch(path: Path) -> None:
    """Mark an entry as used now (its modification time), ignoring one that is gone."""
    with contextlib.suppress(OSError):
        os.utime(path)


def _size(path: Path) -> int:
    """Bytes held by a file, or by every file under a directory."""
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return path.stat().st_size
