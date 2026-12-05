"""Fixed-length windows: the array view of a dataset that models consume."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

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
    #: provenance hash (see :mod:`har_datasets.core.cache`); subsets and copies do not inherit it
    fingerprint: str | None = field(default=None, init=False, compare=False, repr=False)

    def with_fingerprint(self, fingerprint: str | None) -> Windows:
        """A shallow copy carrying ``fingerprint`` (arrays are shared, not copied)."""
        out = replace(self)
        object.__setattr__(out, "fingerprint", fingerprint)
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
            scale=np.array(self.scale),
            view_names=np.array(list(self.views), dtype=str),
            view_fs=np.array([v.fs for v in self.views.values()], dtype=np.float64),
            view_offsets=np.array([v.offset for v in self.views.values()], dtype=np.float64),
            **{f"view_{i}": v.X for i, v in enumerate(self.views.values())},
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
            )
            fingerprint = str(z["fingerprint"]) if "fingerprint" in z else ""
        return w.with_fingerprint(fingerprint or None)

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

        return out.with_fingerprint(derive(self.fingerprint, f"view:{name}"))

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
        )

    def __repr__(self) -> str:
        scales = ""
        if self.views:
            shapes = {self.scale: self.X.shape[1:], **{k: v.X.shape[1:] for k, v in self.views.items()}}
            scales = ", scales={" + ", ".join(f"{k!r}: {s}" for k, s in shapes.items()) + "}"
        return (
            f"Windows({self.dataset!r}, X={self.X.shape}, classes={len(np.unique(self.y))}, "
            f"subjects={len(np.unique(self.subjects))}, fs={self.fs:g}Hz{scales})"
        )

    def class_counts(self) -> pd.Series:
        """Number of windows per class."""
        return pd.Series(self.y).value_counts().sort_index()
