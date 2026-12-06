"""Session-level cleaning: missing data, saturation, edges, unlabelled stretches and short sessions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from har_datasets.core.dataset import UNLABELLED, HARDataset, Session
from har_datasets.logging import logger
from har_datasets.transforms._select import map_channels


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` of the runs of True in a 1-D boolean array."""
    padded = np.r_[False, mask, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _keep(session: Session, mask: np.ndarray, min_samples: int = 1) -> list[Session]:
    """Split a session into the contiguous runs where ``mask`` is True; pieces get a ``part`` meta suffix.

    Every task's labels are cut with the data (see :meth:`~har_datasets.core.dataset.Session.take`).
    """
    runs = [(a, b) for a, b in _runs(mask) if b - a >= min_samples]
    if len(runs) == 1 and runs[0] == (0, len(session)):
        return [session]
    base = session.meta.get("part")
    out = []
    for i, (a, b) in enumerate(runs):
        part = f"{base}.{i}" if base else str(i)
        out.append(replace(session.take(slice(a, b)), meta={**session.meta, "part": part}))
    return out


def _resplit(ds: HARDataset, masks: Iterable[np.ndarray], min_samples: int = 1) -> HARDataset:
    sessions = tuple(piece for s, m in zip(ds.sessions, masks, strict=True) for piece in _keep(s, m, min_samples))
    if len(sessions) != len(ds.sessions):
        logger.debug("{}: {} -> {} sessions", ds.name, len(ds.sessions), len(sessions))
    return replace(ds, sessions=sessions)


def interpolate_missing(ds: HARDataset, max_gap: float = 1.0) -> HARDataset:
    """Linearly interpolate non-finite runs up to ``max_gap`` seconds; split sessions at longer ones.

    Args:
        ds: Input dataset.
        max_gap: Longest gap (seconds) to fill.

    Returns:
        A dataset with only finite values.
    """
    limit = round(max_gap * ds.fs)
    sessions: list[Session] = []
    for s in ds.sessions:
        bad = ~np.isfinite(s.data)
        if not bad.any():
            sessions.append(s)
            continue
        data = s.data.astype(np.float64)
        t = np.arange(len(s))
        drop = np.zeros(len(s), dtype=bool)
        for c in range(data.shape[1]):
            missing = bad[:, c]
            if missing.all():
                drop[:] = True
                break
            for a, b in _runs(missing):
                if b - a > limit or a == 0 or b == len(s):
                    drop[a:b] = True
            data[:, c] = np.interp(t, t[~missing], data[~missing, c])
        sessions += _keep(replace(s, data=data.astype(np.float32)), ~drop)
    return replace(ds, sessions=tuple(sessions))


def clip(
    ds: HARDataset, low: float | None = None, high: float | None = None, modalities: Iterable[str] | None = None
) -> HARDataset:
    """Clip values to ``[low, high]`` (e.g. a common sensor range across datasets)."""
    return map_channels(ds, modalities, lambda x: np.clip(x, low, high))


def trim(ds: HARDataset, start: float = 0.0, end: float = 0.0) -> HARDataset:
    """Drop ``start`` seconds from the beginning and ``end`` seconds from the end of every session."""
    a, b = round(start * ds.fs), round(end * ds.fs)
    sessions = tuple(s.take(slice(a, len(s) - b)) for s in ds.sessions if len(s) > a + b)
    return replace(ds, sessions=sessions)


def drop_unlabelled(ds: HARDataset, max_gap: float = 0.0) -> HARDataset:
    """Remove unlabelled stretches longer than ``max_gap`` seconds, splitting sessions around them.

    Shorter unlabelled stretches are kept (windowing can still exclude them via purity). Only the target task's labels
    count (the activity, unless :meth:`~har_datasets.core.dataset.HARDataset.task` chose another); every task's
    labels are cut alike.
    """
    limit = round(max_gap * ds.fs)
    masks = []
    for s in ds.sessions:
        keep = np.ones(len(s), dtype=bool)
        for a, b in _runs(s.labels == UNLABELLED):
            if b - a > limit:
                keep[a:b] = False
        masks.append(keep)
    return _resplit(ds, masks)


def min_duration(ds: HARDataset, seconds: float) -> HARDataset:
    """Drop sessions shorter than ``seconds``."""
    n = seconds * ds.fs
    return replace(ds, sessions=tuple(s for s in ds.sessions if len(s) >= n))
