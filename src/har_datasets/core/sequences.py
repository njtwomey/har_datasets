"""Windows in time order: which windows form one continuous stretch of recording, and in what order.

The windows of one recording (one subject's session) that follow each other form a *chain*. Sequence models
(:mod:`har_datasets.models.sequence`) and segment metrics (:mod:`har_datasets.evaluation.timeline`) work on
chains. A chain breaks wherever windows are missing (dropped as unlabelled or impure, say), so nothing links
windows that were not neighbours in time.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from har_datasets.core.types import IntArray

#: consecutive windows further apart than this many typical steps start a new chain
MAX_GAP = 1.5


def recording_codes(subjects: ArrayLike, sessions: ArrayLike) -> IntArray:
    """One integer per distinct (subject, session) pair.

    Example:
        >>> recording_codes(["a", "a", "b"], [0, 1, 0]).tolist()
        [0, 1, 2]
    """
    keys = np.char.add(np.char.add(np.asarray(subjects, dtype=str), "\x1f"), np.asarray(sessions).astype(str))
    return np.unique(keys, return_inverse=True)[1].astype(np.intp)


def typical_step(codes: ArrayLike, start: ArrayLike) -> float | None:
    """The usual time between consecutive windows of a recording (the median), or None if none has two."""
    c, s = np.asarray(codes), np.asarray(start, dtype=np.float64)
    order = np.lexsort((s, c))
    c, s = c[order], s[order]
    d = np.diff(s)[np.diff(c) == 0]
    d = d[d > 0]
    return float(np.median(d)) if len(d) else None


def chains(
    codes: ArrayLike, start: ArrayLike, *, step: float | None = None, max_gap: float = MAX_GAP
) -> list[IntArray]:
    """The chains: index arrays, each in time order.

    Args:
        codes: Recording of each window (see :func:`recording_codes`).
        start: Start time of each window, in seconds.
        step: Time between consecutive windows (default: :func:`typical_step`).
        max_gap: A gap of more than ``max_gap * step`` seconds breaks a chain.

    Returns:
        One index array per chain, ordered by recording and then time.

    Example:
        >>> [c.tolist() for c in chains([0, 0, 0, 1], [1.0, 0.0, 5.0, 0.0])]
        [[1, 0], [2], [3]]
    """
    c, s = np.asarray(codes), np.asarray(start, dtype=np.float64)
    if len(c) == 0:
        return []
    order = np.lexsort((s, c))
    step = typical_step(c, s) if step is None else step
    breaks = np.diff(c[order]) != 0
    if step is not None:
        breaks |= np.diff(s[order]) > max_gap * step
    return np.split(order.astype(np.intp), np.flatnonzero(breaks) + 1)
