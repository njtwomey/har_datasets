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


def _runs(labels):
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((start, i, labels[start]))
            start = i
    return out


def _reference(chains_true, chains_pred):
    """Segment metrics by their definitions (Ward et al. 2011 events; Lea et al. 2017 edit score and F1@k)."""
    T, P, edits, lengths = [], [], [], []
    for k, (yt, yp) in enumerate(zip(chains_true, chains_pred, strict=True)):
        rt, rp = _runs(yt), _runs(yp)
        T += [(k, *r) for r in rt]
        P += [(k, *r) for r in rp]
        edits.append(1 - _levenshtein(np.array([r[2] for r in rt]), np.array([r[2] for r in rp])) /
                     max(len(rt), len(rp)))  # fmt: skip
        lengths.append(len(yt))

    def overlap(a, b):
        return a[0] == b[0] and a[3] == b[3] and a[1] < b[2] and b[1] < a[2]

    t_hits = [[j for j, p in enumerate(P) if overlap(t, p)] for t in T]
    p_hits = [[i for i, t in enumerate(T) if overlap(t, p)] for p in P]
    true_events = dict.fromkeys(("correct", "fragmented", "merged", "fragmented_merged", "deleted"), 0)
    for i in range(len(T)):
        frag, merged = len(t_hits[i]) >= 2, any(len(p_hits[j]) >= 2 for j in t_hits[i])
        kind = "deleted" if not t_hits[i] else ("fragmented_merged" if frag and merged else "fragmented" if frag
                                                  else "merged" if merged else "correct")  # fmt: skip
        true_events[kind] += 1
    pred_events = dict.fromkeys(("correct", "fragmenting", "merging", "fragmenting_merging", "inserted"), 0)
    for j in range(len(P)):
        merging, frag = len(p_hits[j]) >= 2, any(len(t_hits[i]) >= 2 for i in p_hits[j])
        kind = "inserted" if not p_hits[j] else ("fragmenting_merging" if frag and merging else "fragmenting" if frag
                                                   else "merging" if merging else "correct")  # fmt: skip
        pred_events[kind] += 1
    f1 = {}
    for threshold in (0.1, 0.25, 0.5):
        tp = fp = 0
        used = np.zeros(len(T), dtype=bool)
        for p in P:
            ious = [(min(p[2], t[2]) - max(p[1], t[1])) / (max(p[2], t[2]) - min(p[1], t[1]))
                    if t[0] == p[0] and t[3] == p[3] else 0.0 for t in T]  # fmt: skip
            best = int(np.argmax(ious))
            if ious[best] >= threshold and not used[best]:
                tp, used[best] = tp + 1, True
            else:
                fp += 1
        f1[threshold] = 2 * tp / (2 * tp + fp + (len(T) - used.sum()))
    return true_events, pred_events, f1, float(np.average(edits, weights=lengths)), len(T), len(P)


def test_matches_definitions_on_random_timelines():
    rng = np.random.default_rng(0)
    for _ in range(150):
        chains_true, chains_pred, subjects, start = [], [], [], []
        for k in range(int(rng.integers(1, 4))):
            n = int(rng.integers(1, 40))
            yt = np.repeat(rng.choice(list("abc"), n), rng.integers(1, 6, n))[:n]
            yp = np.where(rng.random(n) < rng.uniform(0.3, 0.95), yt, rng.choice(list("abc"), n))
            if rng.random() < 0.3:
                yp = np.roll(yt, int(rng.integers(-3, 4)))  # shifted boundaries
            chains_true.append(list(yt))
            chains_pred.append(list(yp))
            subjects += [f"s{k}"] * n
            start += list(np.arange(n, dtype=float))
        m = segment_metrics(np.concatenate(chains_true), np.concatenate(chains_pred), subjects, [0] * len(subjects),
                            start, step=1.0)  # fmt: skip
        true_events, pred_events, f1, edit, n_true, n_pred = _reference(chains_true, chains_pred)
        assert m.true_events.model_dump(exclude={"n"}) == true_events
        assert m.predicted_events.model_dump(exclude={"n"}) == pred_events
        assert (m.f1_at_10, m.f1_at_25, m.f1_at_50) == pytest.approx((f1[0.1], f1[0.25], f1[0.5]), abs=1e-12)
        assert m.edit_score == pytest.approx(edit, abs=1e-12)
        assert (m.true_segments, m.predicted_segments) == (n_true, n_pred)
