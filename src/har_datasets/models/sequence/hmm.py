"""HMM-style smoothing of a classifier's probabilities: the baseline second stage of a two-stage sequence model.

The stage-1 probabilities divided by the class priors serve as HMM likelihoods (``p(x | y) ~ p(y | x) / p(y)``), with
transition probabilities and the probability of the first label of a chain (the class priors) counted from the
training labels. Nothing is learnt beyond counting; a chain of one window gets the stage-1 probabilities back.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from har_datasets.core.types import FloatArray, IntArray


def count(codes: IntArray, parts: Sequence[IntArray], n_classes: int) -> tuple[FloatArray, FloatArray]:
    """Log transition probabilities (add-one smoothed) and log class priors, counted from labelled chains.

    Args:
        codes: Every window's class code.
        parts: The chains.
        n_classes: Number of classes.

    Returns:
        ``(log_transitions, log_prior)``: rows of the transitions are the previous label, columns the next.
    """
    counts = np.ones((n_classes, n_classes))  # add-one smoothing
    pairs = [p for p in parts if len(p) > 1]
    if pairs:
        previous = np.concatenate([p[:-1] for p in pairs])
        following = np.concatenate([p[1:] for p in pairs])
        np.add.at(counts, (codes[previous], codes[following]), 1.0)
    log_transitions = np.log(counts / counts.sum(1, keepdims=True))
    log_prior = np.log(np.bincount(codes, minlength=n_classes) / len(codes))
    return log_transitions, log_prior


def emissions(P: FloatArray, log_prior: FloatArray, parts: Sequence[IntArray], floor: float) -> FloatArray:
    """HMM emission scores from stage-1 probabilities ``P`` (clipped to at least ``floor``).

    Scaled likelihoods ``log p(y | x) - log p(y)``; the first window of every chain also gets the prior ``log p(y)``.
    """
    E: FloatArray = np.log(np.clip(P, floor, 1.0)) - log_prior
    E[[p[0] for p in parts if len(p)]] += log_prior
    return E
