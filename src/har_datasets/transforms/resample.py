"""Sampling-rate conversion."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from har_datasets.core.dataset import HARDataset
from har_datasets.logging import logger


def resample(ds: HARDataset, fs: float, max_denominator: int = 1000) -> HARDataset:
    """Resample every session to ``fs`` Hz.

    Signals use polyphase filtering (anti-aliased, ``padtype="line"`` to limit edge effects); labels take
    the nearest original sample.
    """
    if fs == ds.fs:
        return ds
    ratio = (Fraction(str(fs)) / Fraction(str(ds.fs))).limit_denominator(max_denominator)
    up, down = ratio.numerator, ratio.denominator
    logger.debug("{}: resampling {:g} Hz -> {:g} Hz (up={}, down={})", ds.name, ds.fs, fs, up, down)
    sessions = []
    for s in ds.sessions:
        if len(s) < 2:
            continue
        data = resample_poly(s.data.astype(np.float64), up, down, axis=0, padtype="line").astype(np.float32)
        idx = np.minimum(np.round(np.arange(data.shape[0]) * down / up).astype(np.int64), len(s) - 1)
        sessions.append(replace(s, data=data, labels=s.labels[idx]))
    return replace(ds, fs=float(fs), sessions=tuple(sessions))
