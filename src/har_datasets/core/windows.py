"""Fixed-length windows: the array view of a dataset that models consume."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from har_datasets.core.dataset import ACTIVITY
from har_datasets.core.info import ChannelSpec
from har_datasets.core.types import Float32Array, FloatArray, IntArray, StrArray


@dataclass(frozen=True, eq=False)
class View:
    """One extra time scale of a set of :class:`Windows` (row ``i`` is the same tick as ``Windows.X[i]``).

    Attributes:
        X: ``(n_windows, n_channels, n_timesteps)`` float32 at this scale's own length and sampling rate.
        fs: Sampling rate of ``X`` (long scales are often decimated).
        offset: Start of this scale's windows relative to ``Windows.start``, in seconds (negative when the
            scale reaches further into the past, as end-aligned context windows do).
    """

    X: Float32Array
    fs: float
    offset: float = 0.0


@dataclass(frozen=True, eq=False)
class Track:
    """The labels of one more task (see :attr:`Windows.tasks`), row-aligned with ``Windows.X``.

    Attributes:
        y: Label of every window (``""`` where the task has none), by the same rule as ``Windows.y``.
        purity: Fraction of each window covered by its label.
        classes: The task's classes.
    """

    y: StrArray
    purity: FloatArray
    classes: tuple[str, ...]

    def __getitem__(self, idx: IntArray | NDArray[np.bool_] | slice) -> Track:
        """The labels of a subset of windows."""
        return Track(y=self.y[idx], purity=self.purity[idx], classes=self.classes)


@dataclass(frozen=True, eq=False)
class Windows:
    """Windowed data.

    * ``X``: ``(n_windows, n_channels, n_timesteps)`` float32 (channels-first, PyTorch convention)
    * ``y``: ``(n_windows,)`` string labels
    * ``subjects`` / ``sessions`` / ``start``: provenance of each window (``start`` in seconds)
    * ``groups``: alias of ``subjects``, pass it to scikit-learn group-aware splitters

    Multi-scale windows (from a :class:`~har_datasets.flows.Ticker`) carry several time scales of the same
    ticks: ``X`` is the scale named ``scale`` (the one labels are computed on) and ``views`` holds the
    others, row-aligned with ``X``. :meth:`view` turns any scale into plain windows, so everything that
    accepts windows accepts each scale.

    Windows of a dataset with several tasks (say the activity and the room) carry every task's labels: ``y`` is
    those of the ``target`` task and ``tasks`` holds the others. :meth:`task` makes another task the target, so
    everything that accepts windows learns and evaluates each task: ``hd.fit_evaluate(w.task("location"), model)``.
    """

    X: Float32Array
    y: StrArray
    subjects: StrArray
    sessions: NDArray[np.int32]
    start: FloatArray
    purity: FloatArray
    fs: float
    channels: tuple[ChannelSpec, ...]
    classes: tuple[str, ...]
    dataset: str
    splits: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: name of the time scale of ``X`` (``""`` for plain windows, e.g. ``"1s"`` for multi-scale ones)
    scale: str = ""
    #: the other time scales of the same rows, by name (empty for plain windows)
    views: Mapping[str, View] = field(default_factory=dict)
    #: the task ``y``, ``purity`` and ``classes`` belong to
    target: str = ACTIVITY
    #: the labels of every other task, by name (empty for datasets with only the activity)
    tasks: Mapping[str, Track] = field(default_factory=dict)
    #: provenance hash (see :mod:`har_datasets.core.cache`); subsets and copies do not inherit it
    fingerprint: str | None = field(default=None, init=False, compare=False, repr=False)
    #: how the windows were made, as JSON (the flow or pool and its source); recorded in evaluation reports
    recipe: str | None = field(default=None, init=False, compare=False, repr=False)

    def with_fingerprint(self, fingerprint: str | None, recipe: str | None = None) -> Windows:
        """A shallow copy carrying ``fingerprint`` and ``recipe`` (default: keep this one's); arrays are shared."""
        out = replace(self)
        object.__setattr__(out, "fingerprint", fingerprint)
        object.__setattr__(out, "recipe", recipe if recipe is not None else self.recipe)
        return out

    def save(self, path: str | Path) -> Path:
        """Write the windows to a single ``.npz`` file (atomically)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        arrays: dict[str, Any] = dict(
            X=self.X,
            y=self.y,
            subjects=self.subjects,
            sessions=self.sessions,
            start=self.start,
            purity=self.purity,
            fs=np.float64(self.fs),
            channels=np.array([c.model_dump_json() for c in self.channels], dtype=str),
            classes=np.array(self.classes, dtype=str),
            dataset=np.array(self.dataset),
            split_names=np.array(list(self.splits), dtype=str),
            split_values=np.array([",".join(v) for v in self.splits.values()], dtype=str),
            fingerprint=np.array(self.fingerprint or ""),
            recipe=np.array(self.recipe or ""),
            scale=np.array(self.scale),
            view_names=np.array(list(self.views), dtype=str),
            view_fs=np.array([v.fs for v in self.views.values()], dtype=np.float64),
            view_offsets=np.array([v.offset for v in self.views.values()], dtype=np.float64),
            **{f"view_{i}": v.X for i, v in enumerate(self.views.values())},
            target=np.array(self.target),
            task_names=np.array(list(self.tasks), dtype=str),
            **{f"task_{i}_y": t.y for i, t in enumerate(self.tasks.values())},
            **{f"task_{i}_purity": t.purity for i, t in enumerate(self.tasks.values())},
            **{f"task_{i}_classes": np.array(t.classes, dtype=str) for i, t in enumerate(self.tasks.values())},
        )
        np.savez(tmp, **arrays)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Windows:
        """Read windows written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            w = cls(
                X=z["X"],
                y=z["y"],
                subjects=z["subjects"],
                sessions=z["sessions"],
                start=z["start"],
                purity=z["purity"],
                fs=float(z["fs"]),
                channels=tuple(ChannelSpec.model_validate_json(str(c)) for c in z["channels"]),
                classes=tuple(str(c) for c in z["classes"]),
                dataset=str(z["dataset"]),
                splits={
                    str(k): tuple(str(v).split(",")) for k, v in zip(z["split_names"], z["split_values"], strict=True)
                },
                scale=str(z["scale"]) if "scale" in z else "",
                views={
                    str(name): View(X=z[f"view_{i}"], fs=float(fs), offset=float(offset))
                    for i, (name, fs, offset) in enumerate(
                        zip(z["view_names"], z["view_fs"], z["view_offsets"], strict=True)
                    )
                }
                if "view_names" in z
                else {},
                target=str(z["target"]) if "target" in z else ACTIVITY,
                tasks={
                    str(name): Track(
                        y=z[f"task_{i}_y"],
                        purity=z[f"task_{i}_purity"],
                        classes=tuple(str(c) for c in z[f"task_{i}_classes"]),
                    )
                    for i, name in enumerate(z["task_names"])
                }
                if "task_names" in z
                else {},
            )
            fingerprint = str(z["fingerprint"]) if "fingerprint" in z else ""
            recipe = str(z["recipe"]) if "recipe" in z else ""
        return w.with_fingerprint(fingerprint or None, recipe or None)

    @property
    def groups(self) -> StrArray:
        """Subject id per window; pass as ``groups=`` to scikit-learn group-aware splitters."""
        return self.subjects

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Names of the channels (axis 1 of ``X``)."""
        return tuple(c.name for c in self.channels)

    @property
    def n_timesteps(self) -> int:
        """Window length in samples."""
        return int(self.X.shape[2])

    @property
    def end(self) -> FloatArray:
        """End time of each window of ``X`` in seconds (for end-aligned multi-scale windows: the tick)."""
        out: FloatArray = self.start + self.n_timesteps / self.fs
        return out

    @cached_property
    def sequences(self) -> FloatArray:
        """``(n, 2)``: each window's recording (one code per subject and session) and start time in seconds.

        Sequence models take it as ``sequences=`` to put windows in time order (the runner passes it to every
        estimator whose ``fit`` accepts it; see :mod:`har_datasets.models.sequence`).
        """
        from har_datasets.core.sequences import recording_codes

        return np.column_stack([recording_codes(self.subjects, self.sessions), self.start]).astype(np.float64)

    def labelled(self) -> Windows:
        """Only the windows with a label (those kept with ``keep_unlabelled`` have label ``""``)."""
        keep = self.y != ""
        if keep.all():
            return self
        out = self[keep]
        if self.fingerprint is None:
            return out
        from har_datasets.core.cache import derive

        return out.with_fingerprint(derive(self.fingerprint, "labelled"), self.recipe)

    @property
    def task_names(self) -> tuple[str, ...]:
        """Every task with labels: the :attr:`target` first, then the others (``("activity",)`` for most windows)."""
        return (self.target, *self.tasks)

    def task(self, name: str, *, labelled: bool = True) -> Windows:
        """The windows with task ``name``'s labels as ``y`` (and its ``purity`` and ``classes``): what to learn.

        The previous target joins :attr:`tasks`, so ``w.task("location").task("activity")`` has the activity labels
        again. Pass the result to anything that takes windows: ``fit_evaluate``, ``fit``, ``fit_features``, plots.

        Args:
            name: One of :attr:`task_names`.
            labelled: Keep only the windows labelled for this task (as :meth:`labelled` does); False keeps every
                row, with label ``""`` where the task has none.

        Returns:
            The windows. A fingerprinted input gives a fingerprinted output, so features and models of every task are
            cached apart.

        Raises:
            KeyError: If there is no such task.
        """
        if name == self.target:
            out = self
        elif name in self.tasks:
            new = self.tasks[name]
            old = Track(y=self.y, purity=self.purity, classes=self.classes)
            tasks = {(self.target if k == name else k): (old if k == name else v) for k, v in self.tasks.items()}
            out = replace(self, y=new.y, purity=new.purity, classes=new.classes, target=name, tasks=tasks)
            if self.fingerprint is not None:
                from har_datasets.core.cache import derive

                out = out.with_fingerprint(derive(self.fingerprint, f"task:{name}"), self.recipe)
        else:
            raise KeyError(f"No task {name!r}; available: {list(self.task_names)}")
        return out.labelled() if labelled else out

    @property
    def scales(self) -> tuple[str, ...]:
        """Names of every time scale: ``scale`` (that of ``X``) first, then the extra ``views``."""
        return (self.scale, *self.views)

    def view(self, name: str) -> Windows:
        """The windows of one time scale as plain windows (same rows, labels and subjects; no extra views).

        Args:
            name: One of :attr:`scales`.

        Returns:
            Single-scale windows. A fingerprinted input gives a fingerprinted view, so per-scale features cache.

        Raises:
            KeyError: If there is no such scale.
        """
        if name == self.scale:
            if not self.views:
                return self
            out = replace(self, views={})
        elif name in self.views:
            v = self.views[name]
            out = replace(self, X=v.X, fs=v.fs, start=self.start + v.offset, scale=name, views={})
        else:
            raise KeyError(f"No time scale {name!r}; available: {list(self.scales)}")
        if self.fingerprint is None:
            return out
        from har_datasets.core.cache import derive

        return out.with_fingerprint(derive(self.fingerprint, f"view:{name}"), self.recipe)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: IntArray | NDArray[np.bool_] | slice) -> Windows:
        """Subset windows by index array, boolean mask or slice."""
        return Windows(
            X=self.X[idx],
            y=self.y[idx],
            subjects=self.subjects[idx],
            sessions=self.sessions[idx],
            start=self.start[idx],
            purity=self.purity[idx],
            fs=self.fs,
            channels=self.channels,
            classes=self.classes,
            dataset=self.dataset,
            splits=self.splits,
            scale=self.scale,
            views={k: View(X=v.X[idx], fs=v.fs, offset=v.offset) for k, v in self.views.items()},
            target=self.target,
            tasks={k: t[idx] for k, t in self.tasks.items()},
        )

    def __repr__(self) -> str:
        scales = ""
        if self.views:
            shapes = {self.scale: self.X.shape[1:], **{k: v.X.shape[1:] for k, v in self.views.items()}}
            scales = ", scales={" + ", ".join(f"{k!r}: {s}" for k, s in shapes.items()) + "}"
        return (
            f"Windows({self.dataset!r}, X={self.X.shape}, classes={len(np.unique(self.y))}, "
            f"subjects={len(np.unique(self.subjects))}, fs={self.fs:g}Hz{scales}{self._tasks_repr()})"
        )

    def _tasks_repr(self) -> str:
        if not self.tasks and self.target == ACTIVITY:
            return ""
        return f", target={self.target!r}, tasks={list(self.tasks)}"

    def class_counts(self) -> pd.Series:
        """Number of windows per class."""
        return pd.Series(self.y).value_counts().sort_index()


def concat_windows(parts: list[Windows], dataset: str) -> Windows:
    """Stack windows with the same channels, sampling rate and time scales (e.g. of several datasets).

    Sessions are renumbered so that every (subject, session) pair stays distinct; classes are unioned. Every task of
    any part is kept, with label ``""`` for the windows of parts without it. The result has no fingerprint (set one
    with :meth:`Windows.with_fingerprint` if it is reproducible).

    Raises:
        ValueError: If the parts differ in channels, sampling rate, window length, scales or target task.
    """
    if not parts:
        raise ValueError("Nothing to concatenate")
    first = parts[0]
    for w in parts[1:]:
        if w.channel_names != first.channel_names or w.fs != first.fs or w.X.shape[2] != first.X.shape[2]:
            raise ValueError(f"Cannot stack {w!r} with {first!r}: channels, sampling rate or length differ")
        if w.scale != first.scale or list(w.views) != list(first.views):
            raise ValueError("Cannot stack windows with different time scales")
        if w.target != first.target:
            raise ValueError(f"Cannot stack windows of tasks {first.target!r} and {w.target!r}; pick one with .task()")
    offsets = np.cumsum([0, *[int(w.sessions.max()) + 1 if len(w) else 0 for w in parts[:-1]]])
    views = {
        name: View(
            X=np.concatenate([w.views[name].X for w in parts]),
            fs=v.fs,
            offset=float(np.average([w.views[name].offset for w in parts], weights=[len(w) for w in parts])),
        )
        for name, v in first.views.items()
    }
    return Windows(
        X=np.concatenate([w.X for w in parts]),
        y=np.concatenate([w.y for w in parts]),
        subjects=np.concatenate([w.subjects for w in parts]),
        sessions=np.concatenate([w.sessions + o for w, o in zip(parts, offsets, strict=True)]).astype(np.int32),
        start=np.concatenate([w.start for w in parts]),
        purity=np.concatenate([w.purity for w in parts]),
        fs=first.fs,
        channels=first.channels,
        classes=tuple(sorted({c for w in parts for c in w.classes})),
        dataset=dataset,
        scale=first.scale,
        views=views,
        target=first.target,
        tasks={name: _stack_task(parts, name) for name in dict.fromkeys(k for w in parts for k in w.tasks)},
    )


def _stack_task(parts: list[Windows], name: str) -> Track:
    """Task ``name``'s labels over all ``parts`` (unlabelled, purity 0, in parts without it)."""
    return Track(
        y=np.concatenate([w.tasks[name].y if name in w.tasks else np.full(len(w), "") for w in parts]).astype(str),
        purity=np.concatenate([w.tasks[name].purity if name in w.tasks else np.zeros(len(w)) for w in parts]),
        classes=tuple(sorted({c for w in parts if name in w.tasks for c in w.tasks[name].classes})),
    )
