"""Segment continuous sessions into fixed-length windows."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from har_datasets.core.dataset import UNLABELLED, HARDataset
from har_datasets.core.windows import Windows
from har_datasets.logging import logger


def make_windows(
    dataset: HARDataset,
    size: float,
    step: float | None = None,
    *,
    label: str = "mode",
    min_purity: float = 0.0,
    keep_unlabelled: bool = False,
) -> Windows:
    """Slide a window of ``size`` seconds with stride ``step`` seconds (default: ``size``, no overlap).

    Windows never cross session boundaries. Each window gets a label by ``label="mode"`` (most
    frequent sample label, including "unlabelled") or ``label="center"``. Windows whose dominant label
    covers less than ``min_purity`` of the window are dropped, as are unlabelled windows unless
    ``keep_unlabelled`` (their label is then ``""``).
    """
    if label not in {"mode", "center"}:
        raise ValueError("label must be 'mode' or 'center'")
    T = round(size * dataset.fs)
    S = round((step if step is not None else size) * dataset.fs)
    if T < 1 or S < 1:
        raise ValueError(f"Window ({size}s) / step ({step}s) shorter than one sample at {dataset.fs}Hz")

    K = len(dataset.classes)
    Xs, codes, subj, sess, start, purity = [], [], [], [], [], []
    for i, s in enumerate(dataset.sessions):
        n = (len(s) - T) // S + 1
        if n <= 0:
            continue
        # (n, C, T) view without copying the session
        Xs.append(sliding_window_view(s.data, T, axis=0)[::S][:n])
        lab = sliding_window_view(s.labels, T)[::S][:n].astype(np.int64) + 1  # 0 == unlabelled
        counts = np.stack([(lab == k).sum(axis=1) for k in range(K + 1)], axis=1)
        mode = counts.argmax(axis=1)
        win_codes = mode if label == "mode" else lab[:, T // 2]
        codes.append(win_codes - 1)
        purity.append(counts[np.arange(n), win_codes] / T)
        subj.append(np.full(n, s.subject, dtype=object))
        sess.append(np.full(n, i, dtype=np.int32))
        start.append(np.arange(n) * S / dataset.fs)

    if not Xs:
        raise ValueError(f"No session of {dataset.name} is long enough for {size}s windows")

    codes_a = np.concatenate(codes)
    purity_a = np.concatenate(purity)
    keep = purity_a >= min_purity
    if not keep_unlabelled:
        keep &= codes_a != UNLABELLED
    # Concatenating the views makes the one copy we need (only of kept windows).
    offsets = np.cumsum([0, *[len(x) for x in Xs]])
    X = np.concatenate([x[keep[a:b]] for x, a, b in zip(Xs, offsets[:-1], offsets[1:], strict=True)], axis=0)
    logger.debug(
        "{}: {} candidate windows of {} samples, kept {} (min_purity={}, keep_unlabelled={})",
        dataset.name, len(codes_a), T, int(keep.sum()), min_purity, keep_unlabelled,
    )  # fmt: skip
    names = np.array(["", *dataset.classes], dtype=object)
    return Windows(
        X=np.ascontiguousarray(X, dtype=np.float32),
        y=names[codes_a[keep] + 1].astype(str),
        subjects=np.concatenate(subj)[keep].astype(str),
        sessions=np.concatenate(sess)[keep],
        start=np.concatenate(start)[keep],
        purity=purity_a[keep],
        fs=dataset.fs,
        channels=dataset.channels,
        classes=dataset.classes,
        dataset=dataset.name,
        splits=dataset.splits,
    )
