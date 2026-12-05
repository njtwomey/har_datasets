"""Shared parsing for the NTNU dual-accelerometer datasets (HARTH, HAR70+).

Both datasets ship one CSV per subject with a ``timestamp`` column, ``back_{x,y,z}`` and
``thigh_{x,y,z}`` acceleration in g from two Axivity AX3 sensors (lower back, right front thigh)
and an integer ``label``. Annotated stretches were cut out of longer recordings, so timestamps have
gaps; some files also carry extra index columns, and one HARTH subject is stored at 100 Hz.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from har_datasets.core.info import imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import RawSession

FS = 50.0
#: timestamp gaps longer than this (seconds) start a new session; shorter ones are interpolated
MAX_GAP = 1.0
#: sessions shorter than this (seconds) are dropped
MIN_DURATION = 1.0

COLUMNS = ("back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z")
CHANNELS = (*imu("lower_back", modalities=("acc",)), *imu("thigh_right", modalities=("acc",)))

LABELS: dict[str, str | None] = {
    "1": "walking",
    "2": "running",
    "3": "shuffling",
    "4": "stairs_up",
    "5": "stairs_down",
    "6": "standing",
    "7": "sitting",
    "8": "lying",
    "13": "cycling",
    "14": "cycling_standing",
    "130": "cycling_inactive",
    "140": "cycling_standing_inactive",
}

AXES_NOTE = (
    "Sensor axes (from the dataset documentation): back x=down, y=left, z=forward; thigh x=down, "
    "y=right, z=backward (so x reads about -1 g when upright)."
)

SESSION_NOTE = (
    "The published files are concatenations of annotated stretches, so timestamps jump. Each subject "
    f"file is split into sessions at timestamp gaps > {MAX_GAP:g} s (session meta: ``segment``, "
    "``offset_s`` = start time in seconds from the start of the file); shorter gaps are bridged by "
    "linear interpolation. Every session is resampled onto a uniform 50 Hz grid with np.interp "
    "(labels: nearest sample). Sessions shorter than 1 s are dropped."
)


def read_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (time in seconds from the first sample, acceleration in m/s^2, integer labels)."""
    df = pd.read_csv(path, usecols=["timestamp", *COLUMNS, "label"], engine="c")
    ns = pd.to_datetime(df["timestamp"], format="ISO8601").to_numpy("datetime64[ns]").astype(np.int64)
    t = (ns - ns[0]) / 1e9
    data = df[list(COLUMNS)].to_numpy(np.float64) * GRAVITY
    labels = df["label"].to_numpy(np.int64)
    if (np.diff(t) < 0).any():
        order = np.argsort(t, kind="stable")
        t, data, labels = t[order], data[order], labels[order]
    return t, data, labels


def _uniform(t: np.ndarray, x: np.ndarray, y: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample one gap-free segment onto a uniform grid at ``fs`` (anti-aliasing when downsampling)."""
    native = 1.0 / float(np.median(np.diff(t)))
    if native > 1.5 * fs and len(t) > 30:
        sos = butter(4, 0.4 * fs, fs=native, output="sos")
        x = sosfiltfilt(sos, x, axis=0)
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fs + 1e-6)) + 1) / fs
    out = np.empty((len(grid), x.shape[1]))
    for c in range(x.shape[1]):
        out[:, c] = np.interp(grid, t, x[:, c])
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    i -= (grid - t[i - 1]) < (t[i] - grid)
    return out, y[i]


def sessions(path: Path, subject: str, fs: float = FS) -> Iterator[RawSession]:
    """Yield the uniformly sampled, gap-free sessions of one subject file."""
    t, data, labels = read_csv(path)
    keep = np.r_[True, np.diff(t) > 0]  # duplicate timestamps would break interpolation
    if not keep.all():
        t, data, labels = t[keep], data[keep], labels[keep]
    bounds = np.r_[0, np.flatnonzero(np.diff(t) > MAX_GAP) + 1, len(t)]
    for k, (a, b) in enumerate(pairwise(bounds)):
        if t[b - 1] - t[a] < MIN_DURATION:
            continue
        x, y = _uniform(t[a:b], data[a:b], labels[a:b], fs)
        yield RawSession(subject=subject, data=x, labels=y, meta={"segment": str(k), "offset_s": f"{t[a]:.2f}"})
