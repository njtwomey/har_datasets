from __future__ import annotations

import numpy as np

from har_datasets.core.sequences import chains, recording_codes, typical_step


def test_recording_codes_distinguish_subject_and_session():
    codes = recording_codes(["a", "a", "b", "b"], [0, 1, 0, 0])
    assert codes[2] == codes[3]
    assert len(set(codes.tolist())) == 3


def test_chains_are_time_ordered_and_break_at_gaps():
    codes = np.array([0, 0, 0, 0, 1, 1])
    start = np.array([3.0, 0.0, 1.0, 2.0, 0.0, 1.0])
    assert typical_step(codes, start) == 1.0
    assert [c.tolist() for c in chains(codes, start)] == [[1, 2, 3, 0], [4, 5]]
    gapped = np.array([0.0, 1.0, 5.0, 6.0, 0.0, 1.0])
    assert [c.tolist() for c in chains(codes, gapped)] == [[0, 1], [2, 3], [4, 5]]
    assert chains([], []) == []


def test_windows_sequences(windows):
    seq = windows.sequences
    assert seq.shape == (len(windows), 2)
    np.testing.assert_array_equal(seq[:, 1], windows.start)
    parts = chains(seq[:, 0], seq[:, 1])
    assert sum(len(p) for p in parts) == len(windows)
    # the synthetic sessions have an unlabelled stretch in the middle: each breaks into two chains
    assert len(parts) == 2 * len(np.unique(seq[:, 0]))
