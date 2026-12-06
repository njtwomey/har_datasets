"""Base class for dataset builders: download raw archives and convert them to :class:`HARDataset`.

Adding a dataset means writing one subclass of :class:`DatasetBuilder` with an ``info`` class
attribute and a ``generate_sessions`` method, decorated with
:func:`har_datasets.datasets.registry.register`.

Preparing a dataset is safe from several processes at once (two notebooks, pytest-xdist, a cluster array job sharing
``HAR_DATA_HOME``, or ``hhar`` and ``hhar_watch``, which share one download). Downloading and extracting hold a lock
file in the dataset's raw directory, and converting and saving hold one in its processed directory. Archives are
extracted, and datasets saved, into a temporary directory that is renamed into place only once it is complete.
"""

from __future__ import annotations

import abc
import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import ValidationError

from har_datasets.core.config import processed_dir, raw_dir
from har_datasets.core.dataset import FORMAT_VERSION, UNLABELLED, HARDataset, Session
from har_datasets.core.info import DatasetInfo, RemoteFile
from har_datasets.core.vocabulary import vocabulary_key
from har_datasets.datasets.archives import extract, extract_nested, is_archive
from har_datasets.logging import logger, timed

#: the fields of :class:`DatasetInfo` that define the processed data: when one of them changes, the processed copy is
#: built again. The other fields (title, notes, ...) are descriptive and are taken from the builder on every load.
SEMANTIC_FIELDS = ("fs", "channels", "labels", "tasks", "files", "splits")
#: rounds of download attempts (each round tries every URL of a file in turn)
RETRIES = 3
#: seconds to wait before the second round of download attempts; the wait doubles after every round
RETRY_PAUSE = 2.0
#: seconds without data after which a download attempt gives up
DOWNLOAD_TIMEOUT = 60.0
#: written into ``extracted/`` once extraction is complete: the name and sha256 of every file it was extracted from
MANIFEST = ".complete"
#: written into ``extracted/`` with the manifest: the relative path and size of every extracted file, so that an
#: extraction that lost a file is extracted again
INVENTORY = ".inventory"
#: relative tolerance of the check of ``RawSession.t`` against ``info.fs`` (see :meth:`DatasetBuilder.build`)
RATE_TOLERANCE = 0.01
_LOCK = ".lock"
#: prefix of the temporary directories that extraction and saving write into before renaming them into place
_TMP = ".tmp-"


@dataclass
class RawSession:
    """What a builder yields: one contiguous recording at ``info.fs``.

    ``data`` columns must follow ``info.channels`` order (or be a DataFrame with those column names),
    be in canonical units and contain no NaNs. ``labels`` are *native* labels whose string form is a
    key of ``info.labels``.

    ``tasks`` holds the native labels of other tasks, one per sample like ``labels``, by task name: each must be
    declared in ``info.tasks``, which maps their string form to classes (e.g. ``tasks={"location": rooms}`` with
    ``info.tasks={"location": {"1": "kitchen", ...}}``). A session without a declared task is unlabelled for it.

    ``t`` optionally gives each sample's time in seconds. When it is given, :meth:`DatasetBuilder.build` checks that
    the samples really are ``1 / info.fs`` apart, which catches a file recorded at another rate.
    """

    subject: str | int
    data: np.ndarray | pd.DataFrame
    labels: Sequence[Hashable] | np.ndarray
    meta: dict[str, str] = field(default_factory=dict)
    tasks: dict[str, Sequence[Hashable] | np.ndarray] = field(default_factory=dict)
    t: np.ndarray | None = None


def _coding(mapping: dict[str, str | None]) -> tuple[tuple[str, ...], dict[str, int]]:
    """The classes of a native label -> class mapping (sorted) and every native label's code (-1: unlabelled)."""
    classes = tuple(sorted({c for c in mapping.values() if c is not None}))
    return classes, {k: (UNLABELLED if v is None else classes.index(v)) for k, v in mapping.items()}


def _semantic(info: DatasetInfo) -> dict[str, Any]:
    """The fields of ``info`` that define the processed data (:data:`SEMANTIC_FIELDS`), as JSON values.

    Files count by name and sha256 only, so a file that moves to another URL does not trigger a rebuild.
    """
    out = info.model_dump(mode="json", include=set(SEMANTIC_FIELDS) - {"files"})
    out["files"] = {f.filename: f.sha256 for f in info.files}
    return out


# ---------------------------------------------------------------------- locks and directories

#: per lock file: a lock shared by the threads of this process, and how deeply the owning thread holds it
_THREAD_LOCKS: dict[str, threading.RLock] = {}
_DEPTH: dict[str, int] = {}
_GUARD = threading.Lock()


@contextlib.contextmanager
def _exclusive(path: Path, waiting: str) -> Iterator[None]:
    """Hold an exclusive lock on the file ``path`` (created if needed) against other processes and threads.

    The lock is re-entrant within a thread, so a method that holds it can call another that takes it too.
    ``waiting`` is logged when the lock is busy.
    """
    key = str(path.absolute())
    with _GUARD:
        local = _THREAD_LOCKS.setdefault(key, threading.RLock())
    with local:
        depth = _DEPTH.get(key, 0)
        _DEPTH[key] = depth + 1
        try:
            if depth:
                yield
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a+b") as fh:
                    _lock_file(fh, waiting)
                    try:
                        yield
                    finally:
                        _unlock_file(fh)
        finally:
            _DEPTH[key] = depth


def _lock_file(fh: IO[bytes], waiting: str) -> None:
    """Block until this process holds the exclusive lock of the open file ``fh``."""
    if sys.platform == "win32":
        import msvcrt

        fh.seek(0)
        logged = False
        while True:
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if not logged:
                    logger.info(waiting)
                    logged = True
                time.sleep(0.5)
    else:
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info(waiting)
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)


def _unlock_file(fh: IO[bytes]) -> None:
    """Release the lock taken by :func:`_lock_file`."""
    if sys.platform == "win32":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _temp_dir(parent: Path, name: str) -> Path:
    """A new, empty directory in ``parent`` to write ``name`` into before it is renamed into place."""
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{_TMP}{name}-", dir=parent))


def _clear_leftovers(parent: Path) -> None:
    """Delete the temporary directories a crashed process left in ``parent`` (the caller holds its lock)."""
    for p in parent.glob(f"{_TMP}*"):
        if p.is_dir():
            logger.debug("Removing leftover {}", p)
            shutil.rmtree(p, ignore_errors=True)


def _replace_dir(new: Path, target: Path) -> None:
    """Rename the directory ``new`` to ``target``, replacing what is there (the caller holds the lock)."""
    old = None
    if target.exists():
        old = target.with_name(f"{_TMP}{target.name}-old-{os.getpid()}-{time.time_ns()}")
        target.rename(old)
    new.rename(target)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def _link(src: Path, dest: Path) -> None:
    """Hard-link ``src`` as ``dest`` (no second copy on disk), or copy it where links are not possible."""
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _read_manifest(root: Path, paths: Sequence[Path], manifest: dict[str, str | None]) -> dict[str, str | None] | None:
    """The manifest of the extraction under ``root``, or None if there is no complete extraction.

    An empty marker comes from a version that did not record the files. It is trusted (and upgraded to
    ``manifest``, removing the nested archives that version kept after extracting them) unless one of the
    downloaded ``paths`` is newer than it.
    """
    marker = root / MANIFEST
    if not marker.is_file():
        return None
    text = marker.read_text().strip()
    if text:
        try:
            recorded = json.loads(text)
        except ValueError:
            return None
        return recorded if isinstance(recorded, dict) else None
    if any(p.stat().st_mtime > marker.stat().st_mtime for p in paths):
        return None
    downloads = [p for p in paths if p.exists()]
    for done in root.rglob("*.extracted"):
        nested = done.with_name(done.name.removesuffix(".extracted"))
        if nested.is_file() and not any(nested.samefile(p) for p in downloads):  # never a download linked here
            nested.unlink()
        done.unlink()
    (root / INVENTORY).write_text(json.dumps(_inventory(root), sort_keys=True))
    marker.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _inventory(root: Path) -> dict[str, int]:
    """The relative path and size of every file under ``root`` (the markers aside)."""
    return {
        p.relative_to(root).as_posix(): p.stat().st_size
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in (MANIFEST, INVENTORY)
    }


def _missing(root: Path) -> list[str]:
    """The files of the inventory under ``root`` that are gone or have another size (none without an inventory)."""
    try:
        recorded = json.loads((root / INVENTORY).read_text())
    except FileNotFoundError:
        return []  # extracted by a version that kept no inventory
    except ValueError:
        return [INVENTORY]
    out = []
    for rel, size in recorded.items():
        try:
            if (root / rel).stat().st_size != size:
                out.append(rel)
        except FileNotFoundError:
            out.append(rel)
    return out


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
        """Fetch every file (verifying its sha256) and extract the archives. Returns the extraction root.

        A file already in the raw directory with the pinned sha256 is not downloaded again, so copying it there by
        hand works offline. Each file is tried from its URL and then its mirrors, for up to :data:`RETRIES` rounds
        with a growing pause in between. Other files are hard-linked into ``extracted/``; archives are extracted
        there, and so are the archives found inside them, which are then deleted (each is a duplicate of what it
        holds, and is extracted again from its download when needed; a download itself is never deleted).

        The archives are extracted again when ``info.files`` changes (the ``.complete`` manifest in ``extracted/``
        records the name and sha256 of every file) or when an extracted file has gone missing or changed size (the
        ``.inventory`` lists them).

        Raises:
            RuntimeError: If a file cannot be downloaded with the pinned sha256.
        """
        raw = self.raw_dir
        with _exclusive(raw / _LOCK, f"{self.name}: waiting for another process to finish downloading into {raw}"):
            paths = [self._fetch(f) for f in self.info.files]
            root = raw / "extracted"
            manifest = {f.filename: f.sha256 for f in self.info.files}
            if _read_manifest(root, paths, manifest) == manifest:
                missing = _missing(root)
                if not missing:
                    return root
                logger.warning(
                    "{}: {} extracted file(s) missing or changed (such as {}); extracting again",
                    self.name,
                    len(missing),
                    missing[0],
                )
            _clear_leftovers(raw)
            logger.info("{}: extracting archives into {}", self.name, root)
            tmp = _temp_dir(raw, root.name)
            try:
                for p in paths:
                    if is_archive(p):
                        extract(p, tmp)
                    else:
                        _link(p, tmp / p.name)
                extract_nested(tmp, keep=paths)
                (tmp / INVENTORY).write_text(json.dumps(_inventory(tmp), sort_keys=True))
                (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True))
                _replace_dir(tmp, root)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)  # only left after a failure
        return root

    def _fetch(self, f: RemoteFile) -> Path:
        """Download one file into the raw directory (unless it is already there with the pinned sha256)."""
        import pooch  # only when downloading: it pulls in tqdm.auto, which warns noisily inside Jupyter

        urls = (f.url, *getattr(f, "mirrors", ()))
        known_hash = f"sha256:{f.sha256}" if f.sha256 else None
        errors: list[Exception] = []
        for attempt in range(RETRIES):
            if attempt:
                pause = RETRY_PAUSE * 2 ** (attempt - 1)
                logger.warning("{}: retrying {} in {:g} s", self.name, f.filename, pause)
                time.sleep(pause)
            for url in urls:
                if (self.raw_dir / f.filename).exists():  # pooch only checks its hash, or downloads it again
                    logger.debug("{}: verifying {}", self.name, f.filename)
                else:
                    logger.info("{}: fetching {} from {}", self.name, f.filename, url)
                downloader = (
                    pooch.HTTPDownloader(progressbar=True, timeout=DOWNLOAD_TIMEOUT)
                    if url.startswith(("http://", "https://"))
                    else None
                )
                try:
                    path = pooch.retrieve(
                        url=url,
                        known_hash=known_hash,
                        fname=f.filename,
                        path=self.raw_dir,
                        progressbar=True,
                        downloader=downloader,
                    )
                except Exception as err:  # network, HTTP and checksum errors all mean: try the next URL
                    logger.warning("{}: fetching {} from {} failed: {}", self.name, f.filename, url, err)
                    errors.append(err)
                    continue
                return Path(path)
        raise RuntimeError(
            f"{self.name}: could not download {f.filename} from {', '.join(urls)} in {RETRIES} rounds; "
            f"last error: {errors[-1]}"
        ) from errors[-1]

    # ------------------------------------------------------------------ conversion

    @abc.abstractmethod
    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the dataset's sessions from the extracted raw files under ``root``."""

    def build(self, root: Path | None = None, *, strict: bool = True) -> HARDataset:
        """Convert raw files into a validated :class:`HARDataset` (without caching it).

        Args:
            root: Extracted raw data; downloaded if None.
            strict: Raise when the data does not match ``info``: another number of subjects than
                ``info.n_subjects``, or a split naming a subject the data lacks. With False these are only logged
                as warnings (for a data release that changed, say).

        Returns:
            The dataset.

        Raises:
            ValueError: If a session has the wrong shape, non-finite values or timestamps (``RawSession.t``) that
                are not ``1 / info.fs`` apart, or (with ``strict``) the data does not match ``info``.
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
            if raw.t is not None:
                self._check_times(raw.t, len(data), raw.subject)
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
        self._check_subjects(ds, strict)
        logger.info("{}: built {} in {:.1f}s", self.name, ds, time.perf_counter() - start)
        return ds

    def _check_subjects(self, ds: HARDataset, strict: bool) -> None:
        """Compare the subjects of ``ds`` with ``info.n_subjects`` and ``info.splits``."""
        subjects = set(ds.subjects)
        problems = []
        if len(subjects) != self.info.n_subjects:
            problems.append(f"info says {self.info.n_subjects} subjects, the data has {len(subjects)}")
        for split, held_out in self.info.splits.items():
            missing = sorted(set(held_out) - subjects)
            if missing:
                problems.append(f"split {split!r} names subjects the data does not have: {missing}")
        if not problems:
            return
        message = f"{self.name}: " + "; ".join(problems)
        if strict:
            raise ValueError(f"{message} (build(strict=False) or prepare(strict=False) accepts it)")
        logger.warning(message)

    def _check_times(self, t: np.ndarray, n: int, subject: str | int) -> None:
        """Check that the sample times ``t`` of a session with ``n`` samples are ``1 / info.fs`` apart.

        Raises:
            ValueError: If ``t`` has the wrong length, does not increase, has a step over 1.5 sample periods, or
                its mean step is more than :data:`RATE_TOLERANCE` away from the period.
        """
        t = np.asarray(t, dtype=np.float64)
        if t.shape != (n,):
            raise ValueError(f"{self.name}: t {t.shape} of subject {subject} does not match data with {n} samples")
        if n < 2:
            return
        steps = np.diff(t)
        period = 1.0 / self.info.fs
        mean = float(t[-1] - t[0]) / (n - 1)
        if (steps <= 0).any() or steps.max() > 1.5 * period or abs(mean - period) > RATE_TOLERANCE * period:
            raise ValueError(
                f"{self.name}: a session of subject {subject} is not sampled at {self.info.fs:g} Hz: steps of "
                f"{mean * 1e3:.3f} ms on average, {steps.min() * 1e3:.3f} to {steps.max() * 1e3:.3f} ms, "
                f"expected {period * 1e3:.3f} ms"
            )

    def _encode(
        self, labels: Sequence[Hashable] | np.ndarray, code_of: dict[str, int], n: int, what: str, where: str
    ) -> np.ndarray:
        """Native labels (one per sample) as int16 class codes.

        Raises:
            ValueError: If there are not ``n`` labels.
            KeyError: If a native label has no class in ``where``.
        """
        native = np.asarray(labels)
        if native.shape != (n,):
            raise ValueError(f"{self.name}: {what} {native.shape} do not match data with {n} samples")
        codes, uniques = pd.factorize(native, use_na_sentinel=False)
        # a missing label reads "nan" whatever pandas made of it (None in pandas 2, NaN in pandas 3)
        keys = ["nan" if pd.isna(u) else str(u) for u in uniques]
        unknown = sorted(set(keys) - code_of.keys())
        if unknown:
            raise KeyError(f"{self.name}: native {what} {unknown} missing from {where}")
        return np.array([code_of[k] for k in keys], dtype=np.int16)[codes]

    # ------------------------------------------------------------------ the processed copy

    @property
    def fingerprint(self) -> str:
        """Provenance hash of the processed dataset.

        It covers the name, the builder ``version``, the storage format, the semantic info (:data:`SEMANTIC_FIELDS`:
        sampling rate, channels, labels, tasks, files and splits) and the kinds of the registered modalities the
        channels use, so changing any of them also invalidates every cached result derived from the dataset.
        """
        from har_datasets.core.fingerprint import derive

        semantic = json.dumps(_semantic(self.info), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(semantic.encode()).hexdigest()
        kinds = vocabulary_key(c.modality for c in self.info.channels)
        return derive("source", f"{self.name}|v{self.version}|f{FORMAT_VERSION}|{digest}|{kinds}")

    def _stale(self) -> list[str] | None:
        """None without a processed copy, else what differs between it and this builder (empty: it is current)."""
        try:
            stored = json.loads((self.processed_dir / "dataset.json").read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return ["dataset.json (unreadable)"]
        if stored.get("format_version") != FORMAT_VERSION:
            return ["format_version"]
        try:
            info = DatasetInfo.model_validate(stored.get("info") or {})
        except ValidationError:
            return ["info (no longer valid)"]
        current, cached = _semantic(self.info), _semantic(info)
        return [k for k in SEMANTIC_FIELDS if current[k] != cached[k]]

    def is_prepared(self) -> bool:
        """Whether a current processed copy exists locally, so that :meth:`prepare` only has to load it."""
        return self._stale() == []

    def prepare(self, force: bool = False, *, strict: bool = True) -> HARDataset:
        """Load the processed dataset, downloading and converting it first if needed.

        The processed copy is built again when ``force`` is set or when it no longer matches the builder: another
        builder ``version``, or a change to the sampling rate, channels, labels, tasks, files or splits of
        ``info`` (:data:`SEMANTIC_FIELDS`). The descriptive fields of ``info`` (title, notes, ...) are taken from
        the builder on every load. Concurrent calls, also from other processes, take turns: one converts, the others
        wait and then load its result.

        Args:
            force: Convert again even if a current processed copy exists.
            strict: Passed to :meth:`build`.

        Returns:
            The dataset, carrying :attr:`fingerprint`, the root of the cache keys of everything derived from it.
        """
        if not force and self.is_prepared():
            return self._load()
        target = self.processed_dir
        with _exclusive(target.parent / _LOCK, f"{self.name}: waiting for another process to finish building it"):
            stale = self._stale()
            if not force and stale == []:  # another process built it while this one waited
                return self._load()
            if stale:
                logger.warning("{}: the processed copy in {} is out of date ({}); converting again", self.name,
                               target, ", ".join(stale))  # fmt: skip
            with _exclusive(self.raw_dir / _LOCK, f"{self.name}: waiting for another process using {self.raw_dir}"):
                ds = self.build(self.download(), strict=strict).with_fingerprint(self.fingerprint)
            _clear_leftovers(target.parent)
            tmp = _temp_dir(target.parent, target.name)
            try:
                with timed(f"{self.name}: saving to {target}"):
                    ds.save(tmp)  # writes dataset.json last
                _replace_dir(tmp, target)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)  # only left after a failure
        return ds

    def _load(self) -> HARDataset:
        """The processed copy, with the builder's current info and fingerprint."""
        target = self.processed_dir
        with timed(f"{self.name}: loading processed data from {target}", level="DEBUG"):
            ds = HARDataset.load(target)
        logger.info("Loaded {}", ds)
        ds = replace(ds, info=self.info, splits=dict(self.info.splits))
        return ds.with_fingerprint(self.fingerprint)
