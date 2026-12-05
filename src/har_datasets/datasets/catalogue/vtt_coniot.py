"""VTT-ConIot: activity recognition of construction workers with IMUs (Mäkelä et al., 2022)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

FS = 100.0
#: source column prefix -> placement (paper, Section 4.2: hip, and near the shoulder of the nondominant
#: arm: on the upper arm and on the back of the shoulder)
_SENSORS = (("trousers", "hip"), ("back", "upper_back_nondominant"), ("hand", "upper_arm_nondominant"))
#: source column stems in channel order (acc, gyro, mag; x, y, z) with the factor to canonical units
_COLUMNS = (
    *((f"A{a}_g", GRAVITY / 2.0) for a in "xyz"),  # raw units are half-g: |acc| = 2.0 at rest
    *((f"G{a}_dps", float(np.pi / 180.0)) for a in "xyz"),
    *((f"M{a}_uT", 1.0) for a in "xyz"),
)
#: every recording starts with a double-jump synchronisation signal; this much is left unlabelled
_SYNC_S = 3.0
_MAX_GAP = int(FS)  # NaN runs up to 1 s are interpolated, longer ones split the session
_FILE_RE = re.compile(r"activity_(\d+)_user_(\d+)_combined\.csv$")


def _channels() -> tuple[ChannelSpec, ...]:
    chans: list[ChannelSpec] = []
    for _, placement in _SENSORS:
        chans += imu(placement, modalities=("acc", "gyro", "mag"))
    return tuple(chans)


INFO = DatasetInfo(
    name="vtt_coniot",
    title="VTT-ConIot: A Realistic Dataset for Activity Recognition of Construction Workers Using IMU Devices",
    authors="Mäkelä et al.",
    year=2022,
    homepage="https://zenodo.org/records/4683703",
    paper="https://doi.org/10.3390/su14010220",
    citation=(
        "@article{makela2022introducing, title={Introducing {VTT-ConIot}: A Realistic Dataset for Activity "
        'Recognition of Construction Workers Using {IMU} Devices}, author={M{\\"a}kel{\\"a}, Satu-Marja and '
        'L{\\"a}ms{\\"a}, Arttu and Ker{\\"a}nen, Janne S. and Liikka, Jussi and Ronkainen, Jussi and Peltola, '
        'Johannes and H{\\"a}iki{\\"o}, Juha and J{\\"a}rvinen, Sari and L{\\\'o}pez, Miguel Bordallo}, '
        "journal={Sustainability}, volume={14}, number={1}, pages={220}, year={2022}, doi={10.3390/su14010220}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=13,
    channels=_channels(),
    labels={
        "0": None,
        "1": "roller_painting",
        "2": "spray_painting",
        "3": "levelling_paint",
        "4": "vacuuming",
        "5": "picking_up",
        "6": "stairs_short_flight",
        "7": "jumping_down_steps",
        "8": "overhead_work_reclined",
        "9": "overhead_work_high",
        "10": "overhead_work_low",
        "11": "crouching_floor_work",
        "12": "kneeling_floor_work",
        "13": "pushing_cart",
        "14": "walking",
        "15": "walking_winding",
        "16": "stairs",
    },
    files=(
        RemoteFile(
            url="https://zenodo.org/api/records/4683703/files/VTT_ConIot_Dataset.zip/content",
            filename="VTT_ConIot_Dataset.zip",
            sha256="2dfb28e14c5996ad8d132fa163f8f1209e555ccc54aba202df1b3e1af27fddca",
        ),
    ),
    description=(
        "13 subjects performing 16 scripted construction-work activities for about one minute each in a "
        "mock-up site (painting with a roller, spraying, levelling; vacuuming, picking up objects; short "
        "stairs, jumping down steps, stairs up and down; overhead work reclined, high and low; crouching and "
        "kneeling floor work; walking straight, walking a slalom, pushing a cart), grouped into 6 tasks in "
        "the paper. Three Aistin iProxoxi 10-DOF IMUs (acc, gyro, mag, barometer) sewn into work clothes at "
        "the hip, the back of the nondominant shoulder and the nondominant upper arm, 100 Hz after the "
        "publisher's alignment. Video-derived COCO pose keypoints are also published but not used."
    ),
    notes=(
        "One 60 s CSV per (activity, user), 207 files: activity 11 (crouch floor) is missing for user 6. "
        "The native label is the activity number in the file name. The readme numbers activities 13-15 as "
        "walk straight, walk winding, pushing cart, but the paper numbers them pushing cart, walk straight, "
        "walk winding; the data follow the paper: for every subject activity 13 has the least upper-arm "
        "rotation (arms on the cart), and activity 15 has by far the most heading reversals of the back "
        "sensor (slalom) for 11 of 13 subjects. Placements follow the paper ('trousers' = hip, 'back' = back "
        "of the nondominant shoulder, 'hand' = nondominant upper arm). Accelerometer columns are documented "
        "in '1/2*Half_gravity' and named _g, but the static norm is 2.0, so values are half-g units "
        "(multiplied by 9.80665/2 to m/s^2); the accelerometer saturates at +-2 g (raw +-4), which clips "
        "about 1-2% of samples in jumping down and stairs. Gyroscope converted from deg/s to rad/s; it "
        "saturates at +-250 deg/s. Magnetometer kept in the documented uT, but it is uncalibrated: hard-iron "
        "offsets of about 60-170 uT dominate the field norm (85-150 uT medians against about 51 uT in "
        "Finland). The barometer (about 0.033 Hz native, sample-and-hold) and the precomputed norms are "
        "dropped. The paper says the native rates are 103 Hz (acc) and 97 Hz (gyro, mag), that gyro and mag "
        "were linearly interpolated to the accelerometer timestamps, and that sensor clocks were aligned "
        "manually (the per-sensor timestamps differ by whole seconds). The combined files are on a uniform "
        "10 ms 'datetime' grid that is used as is (not resampled); the per-sensor timestamps advance about "
        "9.4-9.7 ms per row with an occasional double step, so rows are source samples decimated onto the "
        "grid with timing jitter up to one source sample. Each file is one session (meta 'task'); it would "
        "be split at gaps over 1 s or NaN runs over 1 s, but none occur. The only NaNs are in the last 1-2 "
        "rows of the back or upper-arm sensor in about 100 files; such trailing rows are trimmed. Although "
        "the paper says the double-jump synchronisation signal was removed, every file starts with it "
        "(acceleration spikes beyond 1.8 g, usually ending by 1.5-2 s in quiet tasks); the first 3 s of each "
        "file are therefore unlabelled (native label 0). No official subject-level split; the paper uses "
        "leave-one-subject-out."
    ),
)


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) indices of the True runs in ``mask``."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _segments(t: np.ndarray, x: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [start, stop) ranges without time gaps or NaN runs longer than 1 s, NaN edges trimmed."""
    n = len(t)
    keep = np.ones(n, dtype=bool)
    for col in x.T:
        for s, e in zip(*_runs(np.isnan(col)), strict=True):
            if e - s > _MAX_GAP:
                keep[s:e] = False
    breaks = np.zeros(n, dtype=bool)
    breaks[1:] = np.diff(t) > 1.0
    segs = []
    for s, e in zip(*_runs(keep), strict=True):
        cuts = [s, *(np.flatnonzero(breaks[s + 1 : e]) + s + 1).tolist(), e]
        for a, b in pairwise(cuts):
            ok = np.flatnonzero(~np.isnan(x[a:b]).any(axis=1))
            if len(ok):
                segs.append((a + int(ok[0]), a + int(ok[-1]) + 1))
    return segs


def _fill(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate interior NaNs column by column."""
    x = x.copy()
    idx = np.arange(len(x))
    for col in x.T:
        bad = np.isnan(col)
        if bad.any():
            col[bad] = np.interp(idx[bad], idx[~bad], col[~bad])
    return x


@register
class VTTConIot(DatasetBuilder):
    """VTT-ConIot builder: one session per (activity, user) CSV, first 3 s unlabelled (sync jumps)."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one :class:`RawSession` per gap-free stretch of every combined IMU CSV under ``root``."""
        files = sorted(root.rglob("activity_*_user_*_combined.csv"))
        logger.info("vtt_coniot: reading {} recordings", len(files))
        cols = [f"{src}_{stem}" for src, _ in _SENSORS for stem, _ in _COLUMNS]
        scale = np.array([k for _ in _SENSORS for _, k in _COLUMNS])
        n_sync = int(_SYNC_S * FS)
        for f in files:
            m = _FILE_RE.search(f.name)
            if m is None:
                continue
            activity, user = m.group(1).lstrip("0") or "0", m.group(2).lstrip("0") or "0"
            df = pd.read_csv(f, usecols=["datetime", *cols])
            t = pd.to_timedelta(df["datetime"]).dt.total_seconds().to_numpy(np.float64)
            x = df[cols].to_numpy(np.float64) * scale
            del df
            labels = np.full(len(x), activity, dtype=object)
            labels[:n_sync] = "0"
            segs = _segments(t, x)
            if len(segs) != 1 or segs[0] != (0, len(x)):
                logger.debug("vtt_coniot: {} kept rows {} of {}", f.name, segs, len(x))
            for part, (s, e) in enumerate(segs):
                yield RawSession(
                    subject=user,
                    data=_fill(x[s:e]),
                    labels=labels[s:e],
                    meta={"task": activity, "part": str(part)},
                )
