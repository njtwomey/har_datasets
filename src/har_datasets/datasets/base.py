"""Base class for dataset builders: download raw archives and convert them to :class:`HARDataset`.

Adding a dataset means writing one subclass of :class:`DatasetBuilder` with an ``info`` class
attribute and a ``generate_sessions`` method, decorated with
:func:`har_datasets.datasets.registry.register`.
"""

from __future__ import annotations

import abc
import shutil
import time
from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from har_datasets.core.config import processed_dir, raw_dir
from har_datasets.core.dataset import UNLABELLED, HARDataset, Session
from har_datasets.core.info import DatasetInfo
from har_datasets.datasets.archives import extract, extract_nested, is_archive
from har_datasets.logging import logger, timed


@dataclass
class RawSession:
    """What a builder yields: one contiguous recording at ``info.fs``.

    ``data`` columns must follow ``info.channels`` order (or be a DataFrame with those column names),
    be in canonical units and contain no NaNs. ``labels`` are *native* labels whose string form is a
    key of ``info.labels``.

    ``tasks`` holds the native labels of other tasks, one per sample like ``labels``, by task name: each must be
    declared in ``info.tasks``, which maps their string form to classes (e.g. ``tasks={"location": rooms}`` with
    ``info.tasks={"location": {"1": "kitchen", ...}}``). A session without a declared task is unlabelled for it.
    """

    subject: str | int
    data: np.ndarray | pd.DataFrame
    labels: Sequence[Hashable] | np.ndarray
    meta: dict[str, str] = field(default_factory=dict)
    tasks: dict[str, Sequence[Hashable] | np.ndarray] = field(default_factory=dict)


def _coding(mapping: dict[str, str | None]) -> tuple[tuple[str, ...], dict[str, int]]:
    """The classes of a native label -> class mapping (sorted) and every native label's code (-1: unlabelled)."""
    classes = tuple(sorted({c for c in mapping.values() if c is not None}))
    return classes, {k: (UNLABELLED if v is None else classes.index(v)) for k, v in mapping.items()}


class DatasetBuilder(abc.ABC):
    """Downloads one dataset's raw files and converts them into a :class:`HARDataset`.

    Subclasses set :attr:`info` and implement :meth:`generate_sessions`. Everything else (download with
    checksum verification, extraction, validation, label encoding, caching) is shared.

    Args:
        home: Data root; defaults to the ``HAR_DATA_HOME`` setting.
    """

    info: ClassVar[DatasetInfo]
    #: bump when the conversion logic changes so cached processed data is rebuilt
    version: ClassVar[str] = "1"

    def __init__(self, home: str | Path | None = None) -> None:
        self.home = home

    @property
    def name(self) -> str:
        """The dataset name."""
        return self.info.name

    @property
    def raw_dir(self) -> Path:
        """Where raw downloads are stored."""
        return raw_dir(self.name, self.home)

    @property
    def processed_dir(self) -> Path:
        """Where the processed dataset of this builder version is stored."""
        return processed_dir(self.name, self.home) / f"v{self.version}"

    # ------------------------------------------------------------------ download

    def download(self) -> Path:
        """Fetch (with checksum verification) and extract every file. Returns the extraction root."""
        import pooch  # only when downloading: it pulls in tqdm.auto, which warns noisily inside Jupyter

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        root = self.raw_dir / "extracted"
        done = root / ".complete"
        paths = []
        for f in self.info.files:
            logger.info("{}: fetching {}", self.name, f.filename)
            paths.append(
                Path(
                    pooch.retrieve(
                        url=f.url,
                        known_hash=f"sha256:{f.sha256}" if f.sha256 else None,
                        fname=f.filename,
                        path=self.raw_dir,
                        progressbar=True,
                    )
                )
            )
        if not done.exists():
            logger.info("{}: extracting archives into {}", self.name, root)
            if root.exists():
                shutil.rmtree(root)
            root.mkdir()
            for p in paths:
                if is_archive(p):
                    extract(p, root)
                else:
                    shutil.copy2(p, root / p.name)
            extract_nested(root)
            done.touch()
        return root

    # ------------------------------------------------------------------ conversion

    @abc.abstractmethod
    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the dataset's sessions from the extracted raw files under ``root``."""

    def build(self, root: Path | None = None) -> HARDataset:
        """Convert raw files into a validated :class:`HARDataset` (without caching it).

        Args:
            root: Extracted raw data; downloaded if None.

        Returns:
            The dataset.

        Raises:
            ValueError: If a session has the wrong shape or non-finite values.
            KeyError: If a native label is missing from ``info.labels`` (or ``info.tasks``), or a session has
                labels of a task ``info.tasks`` does not declare.
        """
        root = root if root is not None else self.download()
        info = self.info
        logger.info("{}: converting raw data (builder v{})", self.name, self.version)
        start = time.perf_counter()
        classes, code_of = _coding(info.labels)
        task_coding = {name: _coding(mapping) for name, mapping in info.tasks.items()}
        n_ch = len(info.channels)

        sessions = []
        for raw in self.generate_sessions(root):
            data = raw.data
            if isinstance(data, pd.DataFrame):
                data = data[list(info.channel_names)].to_numpy()
            data = np.asarray(data, dtype=np.float32)
            if data.ndim != 2 or data.shape[1] != n_ch:
                raise ValueError(f"{self.name}: session data has shape {data.shape}, expected (n, {n_ch})")
            if not np.isfinite(data).all():
                raise ValueError(f"{self.name}: subject {raw.subject} has non-finite values")
            codes = self._encode(raw.labels, code_of, len(data), "labels", "info.labels")
            undeclared = sorted(set(raw.tasks) - set(task_coding))
            if undeclared:
                raise KeyError(f"{self.name}: tasks {undeclared} are not declared in info.tasks")
            tasks = {
                name: self._encode(raw.tasks[name], coding[1], len(data), f"{name} labels", f"info.tasks[{name!r}]")
                if name in raw.tasks
                else np.full(len(data), UNLABELLED, dtype=np.int16)
                for name, coding in task_coding.items()
            }
            if len(data):
                meta = {str(k): str(v) for k, v in raw.meta.items()}
                sessions.append(Session(subject=str(raw.subject), data=data, labels=codes, meta=meta, tasks=tasks))

        if not sessions:
            raise RuntimeError(f"{self.name}: no sessions were generated")
        ds = HARDataset(
            name=info.name,
            fs=info.fs,
            channels=info.channels,
            classes=classes,
            sessions=tuple(sessions),
            splits=info.splits,
            info=info,
            tasks={name: coding[0] for name, coding in task_coding.items()},
        )
        n_subj = len(ds.subjects)
        if n_subj != info.n_subjects:
            logger.warning("{}: info says {} subjects, data has {}", self.name, info.n_subjects, n_subj)
        logger.info("{}: built {} in {:.1f}s", self.name, ds, time.perf_counter() - start)
        return ds

    def _encode(
        self, labels: Sequence[Hashable] | np.ndarray, code_of: dict[str, int], n: int, what: str, where: str
    ) -> np.ndarray:
        """Native labels (one per sample) as int16 class codes.

        Raises:
            ValueError: If there are not ``n`` labels.
            KeyError: If a native label has no class in ``where``.
        """
        native = np.asarray(labels).astype(str)
        if native.shape != (n,):
            raise ValueError(f"{self.name}: {what} {native.shape} do not match data with {n} samples")
        uniq, inv = np.unique(native, return_inverse=True)
        unknown = [u for u in uniq if u not in code_of]
        if unknown:
            raise KeyError(f"{self.name}: native {what} {unknown} missing from {where}")
        return np.array([code_of[u] for u in uniq], dtype=np.int16)[inv.reshape(-1)]

    @property
    def fingerprint(self) -> str:
        """Provenance hash of the processed dataset: name, builder version, storage format and file hashes."""
        from har_datasets.core.cache import derive
        from har_datasets.core.dataset import FORMAT_VERSION

        files = ",".join(f.sha256 or f.url for f in self.info.files)
        return derive("source", f"{self.name}|v{self.version}|f{FORMAT_VERSION}|{files}")

    def prepare(self, force: bool = False) -> HARDataset:
        """Load the processed dataset, downloading and converting it first if needed.

        The result carries :attr:`fingerprint`, the root of the cache keys of everything derived from it.
        """
        target = self.processed_dir
        if not force and (target / "dataset.json").exists():
            with timed(f"{self.name}: loading processed data from {target}", level="DEBUG"):
                ds = HARDataset.load(target)
            logger.info("Loaded {}", ds)
            return ds.with_fingerprint(self.fingerprint)
        ds = self.build().with_fingerprint(self.fingerprint)
        with timed(f"{self.name}: saving to {target}"):
            ds.save(target)
        return ds

    def is_prepared(self) -> bool:
        """Whether a processed copy exists locally."""
        return (self.processed_dir / "dataset.json").exists()
