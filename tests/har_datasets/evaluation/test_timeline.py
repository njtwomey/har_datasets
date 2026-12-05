from __future__ import annotations

import numpy as np
import pytest

from har_datasets.evaluation.timeline import _levenshtein, runs, segment_metrics


def _metrics(true, pred, start=None):
    n = len(true)
    start = np.arange(n, dtype=float) if start is None else np.asarray(start, dtype=float)
    return segment_metrics(list(true), list(pred), ["s"] * n, [0] * n, start)


def test_perfect_predictions():
    m = _metrics("aaabbbccc", "aaabbbccc")
    assert m.true_segments == m.predicted_segments == 3
    assert m.over_segmentation == 1 and m.edit_score == 1
    assert m.f1_at_10 == m.f1_at_25 == m.f1_at_50 == 1
    assert m.true_events.correct == 3 and m.predicted_events.correct == 3
    assert m.minutes == pytest.approx(9 / 60)
    assert m.switches_per_minute_true == pytest.approx(2 / (9 / 60))


def test_flicker_fragments_and_inserts():
    m = _metrics("aaaaaabbbbbb", "aabaaabbbbbb")
    assert m.predicted_segments == 4 and m.over_segmentation == pytest.approx(4 / 2)
    t, p = m.true_events, m.predicted_events
    assert t.fragmented == 1 and t.correct == 1  # the a-event is split by a spurious b; the b-event is fine
    assert t.merged == t.fragmented_merged == t.deleted == 0
    assert p.fragmenting == 2 and p.inserted == 1 and p.correct == 1  # the spurious b overlaps no true b
    assert m.edit_score == pytest.approx(1 - 2 / 4)  # [a, b] vs [a, b, a, b]


def test_merge_and_delete():
    m = _metrics("aabbaa", "aaaaaa")  # the b-event is deleted, the two a-events merged into one
    t, p = m.true_events, m.predicted_events
    assert t.deleted == 1 and t.merged == 2
    assert p.merging == 1 and p.n == 1
    assert m.f1_at_10 == pytest.approx(2 * 1 / (3 + 1))


def test_gaps_break_chains():
    m = _metrics("aaaa", "aaaa", start=[0, 1, 10, 11])
    assert m.n_chains == 2 and m.true_segments == 2 and m.switches_per_minute_true == 0


def test_runs_and_levenshtein():
    s, e, lab = runs(np.array(list("aabba")), np.array([0, 0, 0, 0, 1]))
    assert s.tolist() == [0, 2, 4] and e.tolist() == [2, 4, 5] and lab.tolist() == ["a", "b", "a"]
    assert _levenshtein(np.array(list("kitten")), np.array(list("sitting"))) == 3
    assert _levenshtein(np.array(list("abc")), np.array(list("abc"))) == 0
    assert _levenshtein(np.array(list("")), np.array(list("ab"))) == 2
    assert segment_metrics([], [], [], [], []) is None
