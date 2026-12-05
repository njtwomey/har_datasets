"""KU-HAR: An Open Dataset for Heterogeneous Human Activity Recognition (Sikder & Nahid, 2021)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

FloatArray = npt.NDArray[np.float64]

FS = 100.0
_RESET = 1.0  # a timestamp going back by more than this (s) is a clock reset
_JITTER = 0.05  # samples more than this (s) behind the running maximum are out of order and dropped
_BATCH = 0.005  # samples within this (s) of the running maximum belong to one delivery batch
_MAX_GAP = 1.0  # longer gaps (s) split a recording into separate sessions
_MIN_LEN = 1.0  # shorter overlapping acc/gyro stretches (s) are dropped

#: class folder name (without its numeric prefix) -> canonical activity
_LABELS: dict[str, str | None] = {
    "Stand": "standing",
    "Sit": "sitting",
    "Talk-sit": "talking_sitting",
    "Talk-stand": "talking_standing",
    "Stand-sit": "sit_stand_repeated",
    "Lay": "lying",
    "Lay-stand": "lie_stand_repeated",
    "Pick": "picking_up",
    "Jump": "jumping",
    "Push-up": "push_ups",
    "Sit-up": "sit_ups",
    "Walk": "walking",
    "Walk-backwards": "walking_backward",
    "Walk-circle": "walking_circle",
    "Run": "running",
    "Stair-up": "stairs_up",
    "Stair-down": "stairs_down",
    "Table-tennis": "table_tennis",
}

INFO = DatasetInfo(
    name="ku_har",
    title="KU-HAR: An Open Dataset for Heterogeneous Human Activity Recognition",
    authors="Sikder & Nahid",
    year=2021,
    homepage="https://data.mendeley.com/datasets/45f952y38r/5",
    paper="https://doi.org/10.1016/j.patrec.2021.02.024",
    citation=(
        "@article{sikder2021kuhar, title={KU-HAR: An open dataset for heterogeneous human activity "
        "recognition}, author={Sikder, Niloy and Nahid, Abdullah-Al}, journal={Pattern Recognition Letters}, "
        "volume={146}, pages={46--54}, year={2021}, doi={10.1016/j.patrec.2021.02.024}}\n"
        "@misc{sikder2021kuhardata, title={KU-HAR: An Open Dataset for Human Activity Recognition}, "
        "author={Sikder, Niloy and Nahid, Abdullah-Al and Rafi, Ibrahim}, publisher={Mendeley Data}, "
        "version={5}, year={2021}, doi={10.17632/45f952y38r.5}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=89,
    channels=tuple(imu("waist", modalities=("acc_body", "gyro"))),
    labels=_LABELS,
    files=(
        RemoteFile(
            url=(
                "https://data.mendeley.com/public-files/datasets/45f952y38r/files/"
                "d3126562-b795-4eba-8559-310a25859cc7/file_downloaded"
            ),
            filename="Raw_time_domian_data.zip",
            sha256="53f8887a0481518f948ce0181f7a0025c5af4b85481dddd4fface0482e4b62dd",
        ),
    ),
    description=(
        "90 participants (75 male, 15 female; 89 distinct IDs in the release) performing 18 scripted "
        "activities, one activity per recording, with fixed durations (about 1 min for the static and talking "
        "classes and table tennis) or repetition counts (5-10 for the transitions, jumps, push-ups, sit-ups "
        "and picking up) or distances (20 m for the walking and running classes, one flight of stairs). A "
        "smartphone in a waist bag (fanny pack) records accelerometer (gravity removed) and gyroscope at "
        "roughly 100 Hz with irregular timestamps. 1,945 raw recordings, about 17 h in total."
    ),
    notes=(
        "Uses the raw time-domain release (1.Raw_time_domian_data.zip, Mendeley v5), not the trimmed release "
        "or the 3 s subsamples. Each CSV holds acc time, acc x/y/z, gyro time, gyro x/y/z; the readme says "
        "times are in ms but they are in seconds. Acceleration is already in m/s^2 with gravity removed by the "
        "phone (channel modality acc_body; median |acc| ~0.05 m/s^2 while standing or lying); gyroscope is in "
        "rad/s (median |gyro| ~0.01 rad/s at rest, ~0.7 rad/s walking). No unit conversion. Axes are the "
        "phone's device axes; the paper's follow-up describes the phone facing the participant's left side "
        "in the bag, so placement is waist (no side). "
        "Timestamps are irregular (jitter, batched delivery), so each stream is resampled to a uniform 100 Hz "
        "grid by linear interpolation on its own timestamps over the stretch where both streams have data: "
        "exact repeated rows (sample-and-hold) are removed; samples more than 50 ms behind the running "
        "maximum time are dropped as out of order; samples within 5 ms of the running maximum form a "
        "delivery batch whose samples are spread evenly over the interval to the next batch; gaps over 1 s "
        "split the recording into separate sessions (meta 'part'), and overlaps shorter than 1 s are "
        "dropped. Clock resets (time going back by more than 1 s) occur in four recordings: when both "
        "streams reset (1053_F_1: ~20 s discarded) the samples before the reset are discarded; when only "
        "one stream resets (1002_L_5, 1101_S_7) the acc/gyro alignment is unknown and the recording is "
        "skipped. Recordings of subject 1101 come from a different device: acc samples arrive in batches of "
        "~3 per ~24 ms and gyro is held for ~3 rows (effective rate ~40 Hz), and some Run recordings "
        "contain 50-80 s gaps (split). Subject 1101 also shows implausible gyro spikes (up to ~115 rad/s "
        "during jumping, ~85 rad/s running; other subjects stay below ~25 rad/s), left as published. "
        "Byte-identical duplicate files are dropped, keeping the first in path order: 1101_O_4 (=1101_O_2), "
        "1101_O_5 (=1101_O_3), and two table-tennis files filed under two subjects each: 1089_U_2 (=1083_U_2) "
        "and 1090_U_1 (=1089_U_1); the true owner of those two is unknown. Four trailing rows of 1101_O_11 "
        "have NaN gyro and are dropped. Subject IDs 1001-1090 except 1012 and 1059, plus 1101 (89 IDs, while "
        "the paper reports 90 participants); 1101 contributes 111 recordings, far more than anyone else. "
        "Session meta: file (recording name <subject>_<class letter>_<trial>), trial, part. Six Stand-sit "
        "files carry a _0 suffix (1013_E_1_0 to 1013_E_5_0, 1058_E_3_0); they are distinct recordings, not "
        "copies of the unsuffixed ones, and are kept (trial '1_0' etc.). The whole "
        "recording carries its activity label (no trimming of start/end periods; the authors' trimmed "
        "release removes those by hand). 'Talk-stand' may include walking per the readme. There is no "
        "official subject split."
    ),
)


def _resets(t: FloatArray) -> int:
    """Index of the first sample after the last clock reset (0 if there is none)."""
    back = np.flatnonzero(np.diff(t) < -_RESET)
    return int(back[-1]) + 1 if len(back) else 0


def _runs(t: FloatArray, x: FloatArray) -> list[tuple[FloatArray, FloatArray]]:
    """Clean one stream's timestamps and split it into gap-free runs with strictly increasing times."""
    if len(t) < 2:
        return []
    # exact repeated rows: sample-and-hold duplicates
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = ~((t[1:] == t[:-1]) & (x[1:] == x[:-1]).all(axis=1))
    t, x = t[keep], x[keep]
    # out-of-order samples (never raise the running maximum, so one pass is enough)
    cmax = np.maximum.accumulate(t)
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = t[1:] >= cmax[:-1] - _JITTER
    t, x = t[keep], x[keep]
    cmax = np.maximum.accumulate(t)
    new_batch = np.ones(len(t), dtype=bool)
    new_batch[1:] = t[1:] > cmax[:-1] + _BATCH
    starts = np.flatnonzero(new_batch)
    anchors = t[starts]
    cuts = np.flatnonzero(np.diff(anchors) > _MAX_GAP) + 1
    out: list[tuple[FloatArray, FloatArray]] = []
    for bs in np.split(np.arange(len(starts)), cuts):
        if len(bs) < 2:
            continue
        first, last = int(starts[bs[0]]), int(starts[bs[-1] + 1]) if bs[-1] + 1 < len(starts) else len(t)
        b_start = starts[bs] - first
        sizes = np.diff(np.append(b_start, last - first))
        a = anchors[bs]
        step = float(np.median(np.diff(a) / sizes[:-1]))
        span = np.minimum(np.append(np.diff(a), np.inf), sizes * step)
        batch = np.repeat(np.arange(len(bs)), sizes)
        pos = np.arange(last - first) - b_start[batch]
        out.append((a[batch] + pos * span[batch] / sizes[batch], x[first:last]))
    return out


def _resample(t: FloatArray, x: FloatArray, grid: FloatArray) -> FloatArray:
    return np.column_stack([np.interp(grid, t, col) for col in x.T])


def _sessions(path: Path) -> Iterator[tuple[FloatArray, int]]:
    """Uniform 100 Hz acc+gyro segments of one recording, with their part index."""
    raw = pd.read_csv(path, header=None, dtype=np.float64, engine="c").to_numpy()
    if raw.shape[1] != 8:
        raise ValueError(f"ku_har: {path.name} has {raw.shape[1]} columns, expected 8")
    streams = []
    for cols in ((0, 1, 2, 3), (4, 5, 6, 7)):
        block = raw[:, cols]
        block = block[np.isfinite(block).all(axis=1)]
        streams.append((block[:, 0], block[:, 1:]))
    del raw
    (ta, xa), (tg, xg) = streams
    ra, rg = _resets(ta), _resets(tg)
    if (ra > 0) != (rg > 0):
        logger.warning("ku_har: skipping {}: only one stream's clock resets, acc/gyro alignment unknown", path.stem)
        return
    if ra:
        logger.debug("ku_har: {}: discarding {} acc and {} gyro samples before a clock reset", path.stem, ra, rg)
        ta, xa, tg, xg = ta[ra:], xa[ra:], tg[rg:], xg[rg:]
    part = 0
    for t1, x1 in _runs(ta, xa):
        for t2, x2 in _runs(tg, xg):
            lo, hi = max(t1[0], t2[0]), min(t1[-1], t2[-1])
            if hi - lo < _MIN_LEN:
                continue
            grid = lo + np.arange(math.floor((hi - lo) * FS + 1e-9) + 1) / FS
            yield np.concatenate([_resample(t1, x1, grid), _resample(t2, x2, grid)], axis=1), part
            part += 1


@register
class KUHAR(DatasetBuilder):
    """Builder for KU-HAR (raw time-domain recordings); see ``INFO`` for provenance and notes."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one :class:`RawSession` per gap-free stretch of each recording."""
        files = sorted(root.rglob("*.csv"), key=lambda p: (p.parent.name, p.stem))
        if not files:
            raise FileNotFoundError(f"ku_har: no CSV files under {root}")
        seen: dict[str, str] = {}
        for f in files:
            native = f.parent.name.partition(".")[2]
            if native not in _LABELS:
                raise KeyError(f"ku_har: unknown class folder {f.parent.name!r}")
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            if digest in seen:
                logger.warning("ku_har: skipping {}: byte-identical to {}", f.stem, seen[digest])
                continue
            seen[digest] = f.stem
            subject, _, *rest = f.stem.split("_")  # a few names carry a suffix, e.g. 1013_E_3_0
            trial = "_".join(rest)
            for data, part in _sessions(f):
                yield RawSession(
                    subject=subject,
                    data=data,
                    labels=[native] * len(data),
                    meta={"file": f.stem, "trial": trial, "part": str(part)},
                )
