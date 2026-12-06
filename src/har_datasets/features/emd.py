"""Empirical mode decomposition (EMD) features via PyEMD.

EMD is adaptive and nonlinear, which makes it expressive but expensive (it runs per window and channel, in Python):
it uses every core by default (``n_jobs``); consider fewer channels for large datasets. PyEMD is imported only when
features are computed: it loads matplotlib, which ``import har_datasets`` should not.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import numpy as np
from joblib import Parallel, delayed

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures, workers

EMD_STATISTICS = ("energy_ratio", "mean_frequency", "std")


def _imf_stats(rows: FloatArray, fs: float, n_imfs: int, max_iterations: int) -> FloatArray:
    """Statistics for each of the first ``n_imfs`` IMFs of every row; missing IMFs are zero."""
    from PyEMD import EMD  # lazy: PyEMD imports matplotlib

    emd = EMD(MAX_ITERATION=max_iterations)
    out = np.zeros((len(rows), n_imfs, 3))
    for r, x in enumerate(rows):
        if x.std() < 1e-8:
            continue
        imfs = emd(x - x.mean(), max_imf=n_imfs)[:n_imfs]
        total = max(float((imfs**2).sum()), 1e-12)
        for k, imf in enumerate(imfs):
            crossings = np.count_nonzero(np.signbit(imf[1:]) != np.signbit(imf[:-1]))
            out[r, k] = (float((imf**2).sum()) / total, crossings * fs / (2 * len(imf)), float(imf.std()))
    return out


class EMDFeatures(PerChannelFeatures):
    """Energy share, mean (zero-crossing) frequency and spread of the first intrinsic mode functions.

    Args:
        fs: Sampling rate of the windows in Hz (required; feature specs and evaluations pass the windows' rate).
        n_imfs: Number of IMFs summarised.
        max_iterations: Maximum sifting iterations per IMF.
        n_jobs: Parallel workers (joblib semantics; -1, the default: every core). Inside a joblib worker (such as a
            batch of :func:`~har_datasets.features.compute_features`) the rows run in that worker. How the features
            are computed, not what: it is not part of cache keys.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    holds_gil: ClassVar[bool] = True
    execution_params: ClassVar[frozenset[str]] = frozenset({"n_jobs"})

    def __init__(
        self,
        *,
        fs: float,
        n_imfs: int = 3,
        max_iterations: int = 200,
        n_jobs: int | None = -1,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.n_imfs = n_imfs
        self.max_iterations = max_iterations
        self.n_jobs = n_jobs
        self.channel_names = channel_names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        n, c, t = X.shape
        flat = X.reshape(n * c, t)
        chunks = np.array_split(flat, max(1, min(len(flat), 64)))
        jobs = workers(self.n_jobs, len(chunks))
        if jobs == 1:
            parts = [_imf_stats(chunk, self.fs, self.n_imfs, self.max_iterations) for chunk in chunks]
        else:
            parts = Parallel(n_jobs=jobs)(
                delayed(_imf_stats)(chunk, self.fs, self.n_imfs, self.max_iterations) for chunk in chunks
            )
        return np.concatenate(parts).reshape(n, c, self.n_imfs * 3)

    def _statistic_names(self) -> list[str]:
        return [f"imf{k + 1}_{s}" for k in range(self.n_imfs) for s in EMD_STATISTICS]
