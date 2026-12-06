"""In-memory representation of a HAR dataset: a set of uniformly sampled recording sessions."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from har_datasets.core.activities import activity_group
from har_datasets.core.info import ChannelSpec, DatasetInfo
from har_datasets.core.io import atomic_write, write_text
from har_datasets.core.selectors import check_names, is_modality, is_placement, is_site
from har_datasets.core.vocabulary import register_vocabulary, used_vocabulary

if TYPE_CHECKING:
    from har_datasets.core.windows import Windows

FORMAT_VERSION = 1
UNLABELLED = -1
#: the task every dataset has: the activity, labelled through ``DatasetInfo.labels``
ACTIVITY = "activity"
#: what a task name looks like (it also names a column of :meth:`HARDataset.to_frame`)
TASK_NAME = re.compile(r"[a-z][a-z0-9_]*")
#: the parts of a channel name a selection can match, and how messages name several of them
PLURALS = {"placement": "placements", "site": "sites", "modality": "modalities", "axis": "axes"}
#: columns :meth:`HARDataset.to_frame` always has, so no task may be named after them
RESERVED_COLUMNS = frozenset({"subject", "session", "time"})
#: :meth:`HARDataset.save` writes whole sessions into row groups of about this many rows, one row group at a time
ROW_GROUP_ROWS = 2**20


def _frozen(a: np.ndarray) -> np.ndarray:
    """``a`` as a read-only array: itself if it already is one, else a read-only view (the caller's array is kept)."""
    if a.flags.writeable:
        a = a.view()
        a.flags.writeable = False
    return a


def _codes(a: object, what: str) -> np.ndarray:
    """Label codes as int16 (any integer dtype is accepted if its values fit)."""
    arr = np.asarray(a)
    if arr.dtype == np.int16:
        return arr
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{what} must be integer class codes, got dtype {arr.dtype}")
    if arr.size and (arr.min() < np.iinfo(np.int16).min or arr.max() > np.iinfo(np.int16).max):
        raise ValueError(f"{what} codes do not fit in int16")
    return arr.astype(np.int16)


def _check_codes(codes: np.ndarray, n_classes: int, what: str) -> None:
    """Codes must be -1 (unlabelled) or index one of ``n_classes`` classes."""
    if codes.size and (int(codes.min()) < UNLABELLED or int(codes.max()) >= n_classes):
        raise ValueError(
            f"{what} codes span {int(codes.min())}..{int(codes.max())}, but only -1 (unlabelled) and "
            f"0..{n_classes - 1} ({n_classes} classes) are valid"
        )


def _unique(names: Sequence[str], what: str) -> None:
    """Reject repeated names."""
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if list(names).count(n) > 1})
        raise ValueError(f"Duplicate {what}: {dupes}")


@dataclass(frozen=True, eq=False)
class Session:
    """A contiguous, uniformly sampled recording from one subject.

    ``data`` is ``(n_samples, n_channels)`` float32; ``labels`` is ``(n_samples,)`` int16 codes into the
    owning dataset's ``classes`` with ``-1`` for unlabelled samples. ``tasks`` holds the labels of the dataset's
    other tasks (e.g. the room, next to the activity) in the same form, coded by the dataset's ``tasks[name]``.

    The arrays are read-only (other data is converted: float data to float32, integer codes to int16), so results can
    share them, and a cached result cannot be changed by editing another in place: copy an array to change it.
    """

    subject: str
    data: np.ndarray
    labels: np.ndarray
    #: free-form string attributes, e.g. {"trial": "3", "scenario": "ideal"}
    meta: Mapping[str, str] = field(default_factory=dict)
    #: per-sample label codes of every other task, by name (see :attr:`HARDataset.tasks`)
    tasks: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        data = _frozen(np.asarray(self.data, dtype=np.float32))
        if data.ndim != 2:
            raise ValueError(f"Session data must be 2D, got {data.shape}")
        labels = _frozen(_codes(self.labels, "labels"))
        if labels.shape != (data.shape[0],):
            raise ValueError(f"labels {labels.shape} do not match data {data.shape}")
        tasks = {name: _frozen(_codes(codes, f"{name} labels")) for name, codes in self.tasks.items()}
        for name, codes in tasks.items():
            if codes.shape != (data.shape[0],):
                raise ValueError(f"{name} labels {codes.shape} do not match data {data.shape}")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "tasks", tasks)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def take(self, index: slice | np.ndarray) -> Session:
        """The samples at ``index`` (a slice, boolean mask or index array): data, labels and every task's labels."""
        tasks = {k: v[index] for k, v in self.tasks.items()}
        return replace(self, data=self.data[index], labels=self.labels[index], tasks=tasks)


@dataclass(frozen=True, eq=False)
class HARDataset:
    """A collection of sessions sharing a sampling rate, channel layout and label space.

    All transformations return new datasets; nothing is modified in place.

    Labels belong to tasks. Every dataset has the activity; some have more label tracks, such as the room the
    subject is in (``tasks``). One task is the target (``target``, the activity unless :meth:`task` chose
    another): its classes are ``classes`` and its labels ``Session.labels``, and it is what relabelling,
    summaries, plots and windowing use. The others ride along, cut and resampled with the sessions.

    Construction checks the invariants: ``fs > 0``, unique channel names and classes, every session's data has one
    column per channel, and every label code is -1 (unlabelled) or one of the task's classes.
    """

    name: str
    fs: float
    channels: tuple[ChannelSpec, ...]
    classes: tuple[str, ...]
    sessions: tuple[Session, ...]
    splits: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    info: DatasetInfo | None = None
    #: the classes of every other task, by name (e.g. ``{"location": ("bathroom", "kitchen", ...)}``); each session
    #: has that task's labels in ``Session.tasks``
    tasks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: the task ``classes`` and ``Session.labels`` belong to
    target: str = ACTIVITY
    #: provenance hash (see :mod:`har_datasets.core.fingerprint`); not copied by ``dataclasses.replace``, so any
    #: transformation that is not a declarative step yields an un-fingerprinted (never cached) dataset
    fingerprint: str | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "channels", tuple(self.channels))
        object.__setattr__(self, "classes", tuple(self.classes))
        object.__setattr__(self, "sessions", tuple(self.sessions))
        object.__setattr__(self, "tasks", {k: tuple(v) for k, v in self.tasks.items()})
        if not (math.isfinite(self.fs) and self.fs > 0):
            raise ValueError(f"The sampling rate must be positive, got fs={self.fs}")
        _unique([c.name for c in self.channels], "channels")
        _unique(self.classes, "classes")
        for name in (self.target, *self.tasks):
            if not TASK_NAME.fullmatch(name):
                raise ValueError(f"Invalid task name {name!r}: use lower-case letters, digits and _, e.g. 'location'")
            if name in RESERVED_COLUMNS:
                raise ValueError(f"Invalid task name {name!r}: {sorted(RESERVED_COLUMNS)} are reserved column names")
        if self.target in self.tasks:
            raise ValueError(f"Task {self.target!r} is the target, so it cannot also be one of the other tasks")
        for name, classes in self.tasks.items():
            _unique(classes, f"classes of task {name!r}")
        names = set(self.tasks)
        n_channels = len(self.channels)
        for s in self.sessions:
            if set(s.tasks) != names:
                raise ValueError(f"A session of {s.subject} has tasks {sorted(s.tasks)}, expected {sorted(names)}")
            if s.data.shape[1] != n_channels:
                raise ValueError(
                    f"A session of {s.subject} has {s.data.shape[1]} data columns for {n_channels} channels"
                )
            _check_codes(s.labels, len(self.classes), f"{self.target} label")
            for name, codes in s.tasks.items():
                _check_codes(codes, len(self.tasks[name]), f"{name} label")

    def __getstate__(self) -> dict[str, Any]:
        """Pickle with the registered modalities and sites the channels use (so worker processes know them)."""
        return {**self.__dict__, "__vocabulary__": _vocabulary(self.channels)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Register the vocabulary the dataset carries, then restore it."""
        state = dict(state)
        register_vocabulary(state.pop("__vocabulary__", None))
        self.__dict__.update(state)

    def with_fingerprint(self, fingerprint: str | None) -> HARDataset:
        """A shallow copy carrying ``fingerprint`` (arrays are shared, not copied)."""
        out = replace(self)
        object.__setattr__(out, "fingerprint", fingerprint)
        return out

    # ---------------------------------------------------------------- introspection

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Names of all channels, in storage order."""
        return tuple(c.name for c in self.channels)

    @property
    def task_names(self) -> tuple[str, ...]:
        """Every task with labels: the :attr:`target` first, then the others (``("activity",)`` for most datasets)."""
        return (self.target, *self.tasks)

    @property
    def subjects(self) -> list[str]:
        """Distinct subject ids in natural order."""
        return sorted({s.subject for s in self.sessions}, key=_natural_key)

    @property
    def n_samples(self) -> int:
        """Total number of samples over all sessions."""
        return sum(len(s) for s in self.sessions)

    @property
    def duration_hours(self) -> float:
        """Total recording time in hours."""
        return self.n_samples / self.fs / 3600

    def __len__(self) -> int:
        return len(self.sessions)

    def __repr__(self) -> str:
        return (
            f"HARDataset({self.name!r}, fs={self.fs:g}Hz, subjects={len(self.subjects)}, "
            f"sessions={len(self.sessions)}, channels={len(self.channels)}, classes={len(self.classes)}, "
            f"hours={self.duration_hours:.2f}{_tasks_repr(self.target, self.tasks)})"
        )

    def class_durations(self) -> pd.Series:
        """Labelled time per class, in seconds."""
        counts = np.zeros(len(self.classes) + 1, dtype=np.int64)
        for s in self.sessions:
            counts += np.bincount(s.labels.astype(np.int64) + 1, minlength=len(self.classes) + 1)
        idx = ["<unlabelled>", *self.classes]
        return pd.Series(counts / self.fs, index=idx, name="seconds")

    def summary(self) -> pd.DataFrame:
        """Seconds of data per subject and class."""
        rows: dict[str, NDArray[np.int64]] = {}
        for s in self.sessions:
            c = np.bincount(s.labels.astype(np.int64) + 1, minlength=len(self.classes) + 1)
            rows[s.subject] = rows.get(s.subject, 0) + c
        df = pd.DataFrame.from_dict(rows, orient="index", columns=["<unlabelled>", *self.classes]) / self.fs
        return df.loc[sorted(df.index, key=_natural_key)]

    # ---------------------------------------------------------------- transformations

    def task(self, name: str) -> HARDataset:
        """The dataset with task ``name`` as its target: its classes become ``classes``, its labels ``Session.labels``.

        The previous target joins the other tasks, so nothing is lost and ``ds.task("location").task("activity")``
        is ``ds`` again. Use it to relabel, summarise, plot or window by another task (in a flow: the ``Task`` step).

        Args:
            name: One of :attr:`task_names`.

        Returns:
            The same sessions with another target (the dataset itself if ``name`` already is the target).

        Raises:
            KeyError: If the dataset has no such task.
        """
        if name == self.target:
            return self
        if name not in self.tasks:
            raise KeyError(f"No task {name!r}; {self.name} has {list(self.task_names)}")
        sessions = tuple(
            replace(s, labels=s.tasks[name], tasks=_swap(s.tasks, name, self.target, s.labels)) for s in self.sessions
        )
        tasks = _swap(self.tasks, name, self.target, self.classes)
        return replace(self, classes=self.tasks[name], sessions=sessions, tasks=tasks, target=name)

    def select(
        self,
        channels: Iterable[str] | None = None,
        *,
        placements: Iterable[str] | None = None,
        sites: Iterable[str] | None = None,
        modalities: Iterable[str] | None = None,
        axes: Iterable[str] | None = None,
    ) -> HARDataset:
        """Keep a subset of channels, by explicit name and/or placement / site / modality / axis (combined with AND).

        A placement, site or modality that is not in the vocabulary (a typo) raises; one this dataset lacks is
        ignored with a warning (see :mod:`har_datasets.core.selectors`). Explicit channel names must exist.

        Returns:
            The dataset with those channels, in the order given by ``channels`` (else the stored order); the dataset
            itself when every channel is kept in order.

        Raises:
            KeyError: If a named channel does not exist.
            ValueError: If a name is repeated or unknown, or nothing matches.
        """
        keep = list(range(len(self.channels)))
        if channels is not None:
            channels = list(channels)
            missing = sorted(set(channels) - set(self.channel_names))
            if missing:
                raise KeyError(f"Unknown channels {missing}")
            _unique(channels, "channels in the selection")
            index = {c: i for i, c in enumerate(self.channel_names)}
            keep = [index[c] for c in channels]
        known = {"placement": is_placement, "site": is_site, "modality": is_modality, "axis": None}
        for attr, values in (("placement", placements), ("site", sites), ("modality", modalities), ("axis", axes)):
            if values is not None:
                wanted = {values} if isinstance(values, str) else set(values)
                present = {getattr(c, attr) for c in self.channels}
                where = f"select on {self.name}"
                check_names(PLURALS[attr], sorted(wanted), present, known=known[attr], where=where)
                keep = [i for i in keep if getattr(self.channels[i], attr) in wanted]
        if not keep:
            raise ValueError(f"Selection matched no channels of {self.name} (available: {self.channel_names})")
        if keep == list(range(len(self.channels))):
            return self
        sessions = tuple(replace(s, data=np.take(s.data, keep, axis=1)) for s in self.sessions)
        return replace(self, channels=tuple(self.channels[i] for i in keep), sessions=sessions)

    def filter(
        self,
        subjects: Iterable[str] | None = None,
        classes: Iterable[str] | None = None,
        where: Mapping[str, str | Iterable[str]] | Callable[[Session], bool] | None = None,
    ) -> HARDataset:
        """Subset the dataset.

        * ``subjects``: keep sessions from these subjects.
        * ``classes``: mark samples of other classes as unlabelled.
        * ``where``: keep sessions whose ``meta`` matches (e.g. ``{"scenario": "ideal"}``) or a predicate.
        """
        ds = self
        if where is not None:
            if callable(where):
                pred = where
            else:
                allowed = {k: {v} if isinstance(v, str) else set(v) for k, v in where.items()}
                pred = lambda s: all(s.meta.get(k) in v for k, v in allowed.items())  # noqa: E731
            ds = replace(ds, sessions=tuple(s for s in ds.sessions if pred(s)))
        if subjects is not None:
            subjects = {str(s) for s in subjects}
            ds = replace(ds, sessions=tuple(s for s in ds.sessions if s.subject in subjects))
        if classes is not None:
            classes = set(classes)
            unknown = classes - set(ds.classes)
            if unknown:
                raise KeyError(f"Unknown classes {sorted(unknown)}")
            ds = ds.relabel({c: (c if c in classes else None) for c in ds.classes})
        return ds

    def relabel(
        self,
        mapping: Mapping[str, str | None] | Callable[[str], str | None] | str,
        *,
        unlabelled: str | None = None,
    ) -> HARDataset:
        """Map the target's classes (the activity, unless :meth:`task` chose another) to others (``None``: unlabelled).

        ``mapping`` may be a dict (classes missing from it are kept), a callable, or ``"coarse"`` to map
        every canonical activity to its coarse group (see :mod:`har_datasets.core.activities`).

        ``unlabelled`` gives the samples that had no label a class of their own, such as ``"null"`` for the time
        between Opportunity's gestures, so that a model learns to say "none of them". Samples that ``mapping`` sends to
        ``None`` stay unlabelled.
        """
        if isinstance(mapping, str):
            if mapping != "coarse":
                raise ValueError(f"Unknown relabel scheme {mapping!r}; use 'coarse', a mapping or a callable")
            if self.target != ACTIVITY:
                raise ValueError(f"'coarse' groups activities, but the target is {self.target!r}: pass a mapping")
            fn: Callable[[str], str | None] = activity_group
        elif callable(mapping):
            fn = mapping
        else:
            table = mapping
            fn = lambda c: table.get(c, c)  # noqa: E731
        targets = [fn(c) for c in self.classes]
        new_classes = tuple(sorted({t for t in (*targets, unlabelled) if t is not None}))
        before = UNLABELLED if unlabelled is None else new_classes.index(unlabelled)
        lut = np.array([before, *[UNLABELLED if t is None else new_classes.index(t) for t in targets]])
        sessions = tuple(replace(s, labels=lut[s.labels.astype(np.int64) + 1].astype(np.int16)) for s in self.sessions)
        return replace(self, classes=new_classes, sessions=sessions)

    def resample(self, fs: float) -> HARDataset:
        """Resample every session to ``fs`` Hz. See :func:`har_datasets.transforms.resample`."""
        from har_datasets.transforms.resample import resample

        return resample(self, fs)

    def map_sessions(
        self, fn: Callable[[np.ndarray], np.ndarray], channels: Sequence[ChannelSpec] | None = None
    ) -> HARDataset:
        """Apply ``fn(data) -> data`` to every session. Pass ``channels`` if the layout changes."""
        channels = tuple(channels) if channels is not None else self.channels
        sessions = []
        for s in self.sessions:
            out = np.asarray(fn(s.data), dtype=np.float32)
            if out.shape != (len(s), len(channels)):
                raise ValueError(f"fn returned {out.shape}, expected {(len(s), len(channels))}")
            sessions.append(replace(s, data=out))
        return replace(self, channels=channels, sessions=tuple(sessions))

    def window(
        self,
        size: float,
        step: float | None = None,
        *,
        label: str = "mode",
        min_purity: float = 0.0,
        keep_unlabelled: bool = False,
    ) -> Windows:
        """Cut sessions into fixed-length windows. See :func:`har_datasets.transforms.make_windows`."""
        from har_datasets.transforms.windowing import make_windows

        return make_windows(
            self, size=size, step=step, label=label, min_purity=min_purity, keep_unlabelled=keep_unlabelled
        )

    # ---------------------------------------------------------------- tabular view and I/O

    def to_frame(self) -> pd.DataFrame:
        """Long format: one row per sample with ``subject, session, time, activity`` and one column per channel.

        The label column is named after the target (``activity``), and every other task has a column of its own
        right after it, then every session metadata key.

        Raises:
            ValueError: If a session metadata key is also the name of a task, a channel or a reserved column.
        """
        taken = {*RESERVED_COLUMNS, *self.task_names, *self.channel_names}
        clashes = sorted({k for s in self.sessions for k in s.meta if k in taken})
        if clashes:
            raise ValueError(
                f"Session metadata {clashes} would share a column with a task, a channel or {sorted(RESERVED_COLUMNS)}"
            )
        frames = []
        cats = pd.CategoricalDtype(list(self.classes))
        task_cats = {k: pd.CategoricalDtype(list(v)) for k, v in self.tasks.items()}
        for i, s in enumerate(self.sessions):
            df = pd.DataFrame(s.data, columns=list(self.channel_names))
            for k, v in s.meta.items():
                df.insert(0, k, v)
            for k in reversed(list(self.tasks)):
                df.insert(0, k, pd.Series(pd.Categorical.from_codes(s.tasks[k].astype(np.int64), dtype=task_cats[k])))
            df.insert(0, self.target, pd.Series(pd.Categorical.from_codes(s.labels.astype(np.int64), dtype=cats)))
            df.insert(0, "time", np.arange(len(s)) / self.fs)
            df.insert(0, "session", np.int32(i))
            df.insert(0, "subject", s.subject)
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    def save(self, directory: str | Path) -> Path:
        """Write ``data.parquet`` (long format, zstd) and ``dataset.json`` (metadata) into ``directory``.

        The table has columns ``subject`` (string), ``session`` (int32), ``label`` (int16), a ``label:<task>``
        (int16) for every other task, and one float32 column per channel (byte-stream-split encoded, which
        compresses sensor data well). It is written a few sessions (one row group) at a time, so saving needs little
        memory beyond the dataset itself. A dataset with only the activity is stored exactly as before tasks existed.

        Each file is written in one piece (see :mod:`har_datasets.core.io`), the table first and ``dataset.json``
        last, so a reader never sees half a file; ``dataset.json`` records the number of samples, which
        :meth:`load` checks against the table. Registered modalities and sites the channels use are recorded too, and
        registered again by :meth:`load`.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        schema = pa.schema(
            [
                ("subject", pa.string()),
                ("session", pa.int32()),
                ("label", pa.int16()),
                *((_task_column(name), pa.int16()) for name in self.tasks),
                *((name, pa.float32()) for name in self.channel_names),
            ]
        )
        with (
            atomic_write(directory / "data.parquet") as f,
            pq.ParquetWriter(
                f,
                schema,
                compression="zstd",
                use_dictionary=["subject"],
                use_byte_stream_split=list(self.channel_names),
            ) as writer,
        ):
            for batch in _row_groups(self.sessions, ROW_GROUP_ROWS):
                table = _sessions_table(batch, self.sessions, schema, list(self.tasks))
                writer.write_table(table, row_group_size=ROW_GROUP_ROWS)
        meta: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "name": self.name,
            "fs": self.fs,
            "channels": [c.model_dump() for c in self.channels],
            "classes": list(self.classes),
            "splits": {k: list(v) for k, v in self.splits.items()},
            "session_meta": [dict(s.meta) for s in self.sessions],
            "info": self.info.model_dump(mode="json") if self.info else None,
            "fingerprint": self.fingerprint,
            "n_samples": self.n_samples,
        }
        if self.tasks:
            meta["tasks"] = {k: list(v) for k, v in self.tasks.items()}
        if self.target != ACTIVITY:
            meta["target"] = self.target
        vocabulary = _vocabulary(self.channels)
        if vocabulary:
            meta["vocabulary"] = vocabulary
        write_text(directory / "dataset.json", json.dumps(meta, indent=2))
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> HARDataset:
        """Read a dataset written by :meth:`save`.

        Columns are read one at a time straight into a single ``(n_samples, n_channels)`` float32 array (the
        sessions are views of it), so peak memory is close to the size of the data itself. Registered modalities and
        sites recorded by :meth:`save` are registered first.

        Raises:
            ValueError: If the format is unknown, or the table does not hold the number of samples recorded.
        """
        directory = Path(directory)
        meta = json.loads((directory / "dataset.json").read_text())
        if meta["format_version"] != FORMAT_VERSION:
            raise ValueError(f"Unsupported format version {meta['format_version']} in {directory}")
        register_vocabulary(meta.get("vocabulary"))
        channels = tuple(ChannelSpec(**c) for c in meta["channels"])
        with pq.ParquetFile(directory / "data.parquet", read_dictionary=["subject"]) as pf:
            session = _read_column(pf, "session")
            n = len(session)
            if "n_samples" in meta and n != meta["n_samples"]:
                raise ValueError(f"{directory} holds {n} samples, but its dataset.json says {meta['n_samples']}")
            bounds = np.flatnonzero(np.diff(session)) + 1
            starts = np.r_[0, bounds] if n else np.zeros(0, dtype=np.int64)
            ends = np.r_[bounds, n] if n else np.zeros(0, dtype=np.int64)
            del session
            # only each session's first subject value is needed, not one Python string per sample
            subjects = [str(s) for s in pf.read(columns=["subject"]).column(0).take(pa.array(starts)).to_pylist()]
            labels = _read_column(pf, "label").astype(np.int16, copy=False)
            task_classes = {k: tuple(v) for k, v in (meta.get("tasks") or {}).items()}
            task_labels = {k: _read_column(pf, _task_column(k)).astype(np.int16, copy=False) for k in task_classes}
            data = np.empty((n, len(channels)), dtype=np.float32)
            for j, c in enumerate(channels):
                _read_column(pf, c.name, out=data[:, j])
        smeta = meta.get("session_meta") or [{}] * len(starts)
        sessions = tuple(
            Session(subject=subj, data=data[a:b], labels=labels[a:b], meta=m,
                    tasks={k: v[a:b] for k, v in task_labels.items()})
            for subj, a, b, m in zip(subjects, starts, ends, smeta, strict=True)
        )  # fmt: skip
        ds = cls(
            name=meta["name"],
            fs=float(meta["fs"]),
            channels=channels,
            classes=tuple(meta["classes"]),
            sessions=sessions,
            splits={k: tuple(v) for k, v in meta["splits"].items()},
            info=DatasetInfo(**meta["info"]) if meta.get("info") else None,
            tasks=task_classes,
            target=meta.get("target", ACTIVITY),
        )
        return ds.with_fingerprint(meta.get("fingerprint"))


def concat(datasets: Sequence[HARDataset], name: str | None = None, prefix_subjects: bool = True) -> HARDataset:
    """Stack datasets with identical ``fs`` and channel names. Classes are unioned.

    Subjects are prefixed with ``<dataset>:`` so they stay distinct (``prefix_subjects=False`` keeps the ids, and
    then refuses ids that occur in more than one dataset: they would merge different people). Every task of any
    dataset is kept (with the union of its classes); sessions of a dataset without that task are unlabelled for it.
    Predefined splits are kept, merged by name (the test subjects of every dataset with that split).

    Raises:
        ValueError: If there is nothing to stack, the datasets differ in sampling rate, channels or target task, or
            unprefixed subject ids collide.
    """
    if not datasets:
        raise ValueError("Nothing to concatenate")
    first = datasets[0]
    for d in datasets[1:]:
        if d.fs != first.fs or d.channel_names != first.channel_names:
            raise ValueError("concat needs identical fs and channel names; use har_datasets.harmonise first")
        if d.target != first.target:
            raise ValueError(f"concat needs the same target task, got {first.target!r} and {d.target!r}")
    if not prefix_subjects:
        owners: dict[str, set[int]] = {}
        for i, d in enumerate(datasets):
            for subject in d.subjects:
                owners.setdefault(subject, set()).add(i)
        shared = sorted((s for s, o in owners.items() if len(o) > 1), key=_natural_key)
        if shared:
            raise ValueError(
                f"Subjects {shared} occur in several datasets: with prefix_subjects=False they would be merged into "
                "one person each; keep the prefixes, or rename the subjects first"
            )
    classes = tuple(sorted({c for d in datasets for c in d.classes}))
    names = list(dict.fromkeys(k for d in datasets for k in d.tasks))
    tasks = {k: tuple(sorted({c for d in datasets for c in d.tasks.get(k, ())})) for k in names}
    sessions = []
    for d in datasets:
        lut = _recode(d.classes, classes)
        luts = {k: _recode(d.tasks[k], tasks[k]) for k in d.tasks}
        for s in d.sessions:
            subject = f"{d.name}:{s.subject}" if prefix_subjects else s.subject
            codes = {
                k: luts[k][s.tasks[k].astype(np.int64) + 1] if k in luts else np.full(len(s), UNLABELLED, np.int16)
                for k in names
            }
            sessions.append(replace(s, subject=subject, labels=lut[s.labels.astype(np.int64) + 1], tasks=codes))
    splits: dict[str, list[str]] = {}
    for d in datasets:
        for split, held_out in d.splits.items():
            splits.setdefault(split, []).extend(f"{d.name}:{s}" if prefix_subjects else s for s in held_out)
    return HARDataset(
        name=name or "+".join(d.name for d in datasets),
        fs=first.fs,
        channels=first.channels,
        classes=classes,
        sessions=tuple(sessions),
        splits={k: tuple(dict.fromkeys(v)) for k, v in splits.items()},
        tasks=tasks,
        target=first.target,
    )


def _vocabulary(channels: Iterable[ChannelSpec]) -> dict[str, list[dict[str, str | bool]]]:
    """The registered modalities and sites the channels use (see :func:`.used_vocabulary`)."""
    channels = list(channels)
    return used_vocabulary([c.modality for c in channels], [c.placement for c in channels])


def _recode(old: Sequence[str], new: Sequence[str]) -> np.ndarray:
    """Look-up table from codes of classes ``old`` (shifted by one, so unlabelled is 0) to codes of ``new``."""
    return np.array([UNLABELLED, *[list(new).index(c) for c in old]], dtype=np.int16)


def _swap[V](tasks: Mapping[str, V], name: str, target: str, value: V) -> dict[str, V]:
    """``tasks`` with ``name`` replaced by the previous ``target`` (holding ``value``), in the same place."""
    return {(target if k == name else k): (value if k == name else v) for k, v in tasks.items()}


def _task_column(name: str) -> str:
    """The parquet column of a task's labels (channel names always have two dots, so this never clashes)."""
    return f"label:{name}"


def _tasks_repr(target: str, tasks: Mapping[str, Sequence[str]]) -> str:
    """``", target='activity', tasks={'location': 9}"`` for a dataset or windows with other tasks, else ``""``."""
    if not tasks and target == ACTIVITY:
        return ""
    sizes = {k: len(v) for k, v in tasks.items()}
    return f", target={target!r}, tasks={sizes}"


def _row_groups(sessions: Sequence[Session], rows: int) -> Iterator[list[int]]:
    """Indices of consecutive sessions grouped into batches of at most ``rows`` samples.

    A session longer than ``rows`` forms a batch of its own (and the parquet writer splits it).
    """
    batch: list[int] = []
    total = 0
    for i, s in enumerate(sessions):
        if batch and total + len(s) > rows:
            yield batch
            batch, total = [], 0
        batch.append(i)
        total += len(s)
    if batch:
        yield batch


def _sessions_table(
    indices: Sequence[int], sessions: Sequence[Session], schema: pa.Schema, tasks: Sequence[str] = ()
) -> pa.Table:
    """The long-format table of the sessions at ``indices`` (see :meth:`HARDataset.save`)."""
    chosen = [sessions[i] for i in indices]
    lengths = np.array([len(s) for s in chosen], dtype=np.int64)
    owner = pa.array(np.repeat(np.arange(len(chosen)), lengths))
    columns = [
        pa.array([s.subject for s in chosen], pa.string()).take(owner),
        pa.array(np.repeat(np.asarray(indices, dtype=np.int32), lengths), pa.int32()),
        pa.array(np.concatenate([s.labels for s in chosen]).astype(np.int16, copy=False), pa.int16()),
        *(pa.array(np.concatenate([s.tasks[k] for s in chosen]).astype(np.int16), pa.int16()) for k in tasks),
    ]
    for j in range(len(schema) - 3 - len(tasks)):
        column = np.concatenate([s.data[:, j] for s in chosen]).astype(np.float32, copy=False)
        columns.append(pa.array(column, pa.float32()))
    return pa.Table.from_arrays(columns, schema=schema)


def _read_column(pf: pq.ParquetFile, name: str, out: np.ndarray | None = None) -> np.ndarray:
    """Read one column of a parquet file as a numpy array, row group by row group into ``out`` if given."""
    column = pf.read(columns=[name]).column(0)
    if out is None:
        return np.asarray(column.to_numpy())
    offset = 0
    for chunk in column.chunks:
        out[offset : offset + len(chunk)] = chunk.to_numpy(zero_copy_only=False)
        offset += len(chunk)
    if offset != len(out):
        raise ValueError(f"Column {name!r} has {offset} rows, expected {len(out)}")
    return out


def _natural_key(s: str) -> list[tuple[int, int, str]]:
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", s) if t]
