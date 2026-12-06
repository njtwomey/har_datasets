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
    """

    subject: str | int
    data: np.ndarray | pd.DataFrame
    labels: Sequence[Hashable] | np.ndarray
    meta: dict[str, str] = field(default_factory=dict)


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
            KeyError: If a native label is missing from ``info.labels``.
        """
        root = root if root is not None else self.download()
        info = self.info
        logger.info("{}: converting raw data (builder v{})", self.name, self.version)
        start = time.perf_counter()
        canonical = info.labels
        classes = tuple(sorted({a for a in canonical.values() if a is not None}))
        code_of = {k: (UNLABELLED if v is None else classes.index(v)) for k, v in canonical.items()}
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
            native = np.asarray(raw.labels).astype(str)
            if native.shape != (data.shape[0],):
                raise ValueError(f"{self.name}: labels {native.shape} do not match data {data.shape}")
            uniq, inv = np.unique(native, return_inverse=True)
            unknown = [u for u in uniq if u not in code_of]
            if unknown:
                raise KeyError(f"{self.name}: native labels {unknown} missing from info.labels")
            codes = np.array([code_of[u] for u in uniq], dtype=np.int16)[inv]
            if len(data):
                meta = {str(k): str(v) for k, v in raw.meta.items()}
                sessions.append(Session(subject=str(raw.subject), data=data, labels=codes, meta=meta))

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
        )
        n_subj = len(ds.subjects)
        if n_subj != info.n_subjects:
            logger.warning("{}: info says {} subjects, data has {}", self.name, info.n_subjects, n_subj)
        logger.info("{}: built {} in {:.1f}s", self.name, ds, time.perf_counter() - start)
        return ds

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
