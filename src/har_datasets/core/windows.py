"""Fixed-length windows: the array view of a dataset that models consume."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from har_datasets.core.info import ChannelSpec
from har_datasets.core.types import Float32Array, FloatArray, IntArray, StrArray


@dataclass(frozen=True, eq=False)
class Windows:
    """Windowed data.

    * ``X``: ``(n_windows, n_channels, n_timesteps)`` float32 (channels-first, PyTorch convention)
    * ``y``: ``(n_windows,)`` string labels
    * ``subjects`` / ``sessions`` / ``start``: provenance of each window (``start`` in seconds)
    * ``groups``: alias of ``subjects``, pass it to scikit-learn group-aware splitters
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
        np.savez(
            tmp,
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
        )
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
        )

    def __repr__(self) -> str:
        return (
            f"Windows({self.dataset!r}, X={self.X.shape}, classes={len(np.unique(self.y))}, "
            f"subjects={len(np.unique(self.subjects))}, fs={self.fs:g}Hz)"
        )

    def class_counts(self) -> pd.Series:
        """Number of windows per class."""
        return pd.Series(self.y).value_counts().sort_index()
