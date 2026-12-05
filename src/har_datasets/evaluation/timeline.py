"""Predictions over time: segments, and the errors that per-window scores cannot see.

Per-window metrics count every window alike. They cannot tell a prediction that flickers between two
activities from one that is a window late at every boundary, though the first is far less usable. Segment
metrics can. They work on *chains*, consecutive windows of one recording (see
:mod:`har_datasets.core.sequences`), and on *segments*, maximal runs of one label within a chain:

* ``over_segmentation``: predicted segments per true segment (1 is ideal; flicker raises it).
* ``switches_per_minute_*``: label changes per minute of recording, true and predicted.
* ``edit_score``: 1 - the edit (Levenshtein) distance between the true and predicted sequences of segment
  labels, over the longer length (Lea et al., 2016). Computed per chain and averaged, weighted by length.
* ``f1_at_10/25/50``: segmental F1 (Lea et al., 2017). A predicted segment is a hit if its intersection over
  union with a true segment of its label reaches the threshold and that true segment was not hit already.
* Ward et al. (2011)'s event errors: every true event is correct, fragmented, merged, both or deleted;
  every predicted event is correct, fragmenting, merging, both or inserted (an event is a run of one class).

References:
    J. A. Ward, P. Lukowicz and H. W. Gellersen. Performance metrics for activity recognition. ACM TIST, 2011.
    C. Lea, A. Reiter, R. Vidal and G. D. Hager. Segmental spatiotemporal CNNs for fine-grained action
    segmentation. ECCV, 2016. C. Lea et al. Temporal convolutional networks for action segmentation and
    detection. CVPR, 2017.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from har_datasets.core.sequences import chains, recording_codes, typical_step
from har_datasets.core.types import IntArray
from har_datasets.evaluation.report import PredictedEvents, SegmentMetrics, TrueEvents

#: IoU thresholds of the segmental F1 scores
F1_THRESHOLDS = (0.1, 0.25, 0.5)


def runs(labels: ArrayLike, chain: ArrayLike) -> tuple[IntArray, IntArray, np.ndarray]:
    """Start, end (exclusive) and label of every run of equal labels, never crossing a chain boundary.

    Args:
        labels: Labels in chain order.
        chain: Chain id of each position (equal ids are contiguous).

    Returns:
        ``(starts, ends, labels)`` of the runs, as positions in the input.

    Example:
        >>> s, e, lab = runs(["a", "a", "b", "b", "b"], [0, 0, 0, 1, 1])
        >>> s.tolist(), e.tolist(), lab.tolist()
        ([0, 2, 3], [2, 3, 5], ['a', 'b', 'b'])
    """
    lab, ch = np.asarray(labels), np.asarray(chain)
    n = len(lab)
    if n == 0:
        return np.zeros(0, np.intp), np.zeros(0, np.intp), lab[:0]
    change = np.ones(n, dtype=bool)
    change[1:] = (lab[1:] != lab[:-1]) | (ch[1:] != ch[:-1])
    starts = np.flatnonzero(change)
    return starts, np.r_[starts[1:], n].astype(np.intp), lab[starts]


def _overlapping(a_s: IntArray, a_e: IntArray, b_s: IntArray, b_e: IntArray) -> tuple[IntArray, IntArray]:
    """For every interval of ``a``, the range ``[lo, hi)`` of the (sorted, disjoint) intervals of ``b`` it overlaps."""
    lo = np.searchsorted(b_e, a_s, side="right")
    hi = np.searchsorted(b_s, a_e, side="left")
    return lo, np.maximum(hi, lo)


def _any_in(flags: np.ndarray, lo: IntArray, hi: IntArray) -> np.ndarray:
    """Whether any of ``flags[lo:hi]`` is set, for every range."""
    cum = np.r_[0, np.cumsum(flags)]
    return np.asarray((cum[hi] - cum[lo]) > 0)


def _levenshtein(a: np.ndarray, b: np.ndarray) -> int:
    """Edit distance between two label sequences (row by row, each row vectorised)."""
    rows, cols = (a, b) if len(a) <= len(b) else (b, a)
    n = len(cols)
    ar = np.arange(n + 1)
    prev = ar.copy()
    for i, x in enumerate(rows, start=1):
        tmp = np.empty(n + 1, dtype=np.int64)
        tmp[0] = i
        tmp[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (cols != x))
        prev = np.minimum.accumulate(tmp - ar) + ar  # insertions along the row
    return int(prev[n])


def _events(
    true: tuple[IntArray, IntArray, np.ndarray], pred: tuple[IntArray, IntArray, np.ndarray]
) -> tuple[TrueEvents, PredictedEvents, dict[float, int]]:
    """Ward et al.'s event categories and segmental-F1 hits, class by class."""
    t_counts = dict.fromkeys(("correct", "fragmented", "merged", "fragmented_merged", "deleted"), 0)
    p_counts = dict.fromkeys(("correct", "fragmenting", "merging", "fragmenting_merging", "inserted"), 0)
    hits = dict.fromkeys(F1_THRESHOLDS, 0)
    for c in np.union1d(true[2], pred[2]):
        ts, te = true[0][true[2] == c], true[1][true[2] == c]
        ps, pe = pred[0][pred[2] == c], pred[1][pred[2] == c]
        t_lo, t_hi = _overlapping(ts, te, ps, pe)
        p_lo, p_hi = _overlapping(ps, pe, ts, te)
        n_t, n_p = t_hi - t_lo, p_hi - p_lo  # predicted events per true event, and vice versa
        frag = n_t >= 2
        merged = _any_in(n_p >= 2, t_lo, t_hi)
        t_counts["deleted"] += int((n_t == 0).sum())
        t_counts["fragmented_merged"] += int((frag & merged).sum())
        t_counts["fragmented"] += int((frag & ~merged).sum())
        t_counts["merged"] += int((merged & ~frag).sum())
        t_counts["correct"] += int(((n_t > 0) & ~frag & ~merged).sum())
        merging = n_p >= 2
        fragmenting = _any_in(frag, p_lo, p_hi)
        p_counts["inserted"] += int((n_p == 0).sum())
        p_counts["fragmenting_merging"] += int((fragmenting & merging).sum())
        p_counts["fragmenting"] += int((fragmenting & ~merging).sum())
        p_counts["merging"] += int((merging & ~fragmenting).sum())
        p_counts["correct"] += int(((n_p > 0) & ~fragmenting & ~merging).sum())
        # segmental F1: each predicted segment's best-overlapping true segment of its class
        if n_p.sum() == 0:
            continue
        j = np.repeat(np.arange(len(ps)), n_p)
        i = p_lo[j] + np.arange(len(j)) - np.repeat(np.cumsum(n_p) - n_p, n_p)
        inter = np.minimum(pe[j], te[i]) - np.maximum(ps[j], ts[i])
        iou = inter / (np.maximum(pe[j], te[i]) - np.minimum(ps[j], ts[i]))
        order = np.lexsort((-iou, j))
        first = order[np.r_[True, j[order][1:] != j[order][:-1]]]
        for thr in F1_THRESHOLDS:
            ok = iou[first] >= thr
            hits[thr] += len(np.unique(i[first][ok]))  # a true segment counts once (later matches are misses)
    true_events = TrueEvents(n=len(true[0]), **t_counts)
    predicted_events = PredictedEvents(n=len(pred[0]), **p_counts)
    return true_events, predicted_events, hits


def segment_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    subjects: ArrayLike,
    sessions: ArrayLike,
    start: ArrayLike,
    *,
    step: float | None = None,
) -> SegmentMetrics | None:
    """Segment metrics of window predictions (see the module docstring).

    Args:
        y_true: True label per window.
        y_pred: Predicted label per window.
        subjects: Subject per window.
        sessions: Session per window (with ``subjects``, identifies the recording).
        start: Start time per window, in seconds.
        step: Time between consecutive windows (default: the typical one in the data).

    Returns:
        The metrics, or None without any window.
    """
    yt, yp = np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str)
    if len(yt) == 0:
        return None
    codes = recording_codes(subjects, sessions)
    start_a = np.asarray(start, dtype=np.float64)
    step = typical_step(codes, start_a) if step is None else step
    parts = chains(codes, start_a, step=step)
    order = np.concatenate(parts)
    chain = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    yt, yp = yt[order], yp[order]
    true, pred = runs(yt, chain), runs(yp, chain)
    true_events, predicted_events, hits = _events(true, pred)
    # edit score per chain, weighted by its length
    t_chain, p_chain = chain[true[0]], chain[pred[0]]
    t_bounds = np.searchsorted(t_chain, np.arange(len(parts) + 1))
    p_bounds = np.searchsorted(p_chain, np.arange(len(parts) + 1))
    edits = np.empty(len(parts))
    for k in range(len(parts)):
        a, b = true[2][t_bounds[k] : t_bounds[k + 1]], pred[2][p_bounds[k] : p_bounds[k + 1]]
        edits[k] = 1 - _levenshtein(a, b) / max(len(a), len(b))
    lengths = np.array([len(p) for p in parts], dtype=np.float64)
    minutes = None if step is None else float(lengths.sum() * step / 60)
    n_true, n_pred = len(true[0]), len(pred[0])

    def f1(tp: int) -> float | None:
        return 2 * tp / (n_true + n_pred) if n_true + n_pred else None

    return SegmentMetrics(
        n_chains=len(parts), minutes=minutes, true_segments=n_true, predicted_segments=n_pred,
        over_segmentation=n_pred / n_true if n_true else None,
        switches_per_minute_true=(n_true - len(parts)) / minutes if minutes else None,
        switches_per_minute_predicted=(n_pred - len(parts)) / minutes if minutes else None,
        edit_score=float(np.average(edits, weights=lengths)),
        f1_at_10=f1(hits[0.1]), f1_at_25=f1(hits[0.25]), f1_at_50=f1(hits[0.5]),
        true_events=true_events, predicted_events=predicted_events,
    )  # fmt: skip


def frame_segments(frame: pd.DataFrame) -> SegmentMetrics | None:
    """:func:`segment_metrics` of a predictions frame (``y_true, y_pred, subject, session, start`` columns)."""
    return segment_metrics(frame["y_true"], frame["y_pred"], frame["subject"], frame["session"], frame["start"])
