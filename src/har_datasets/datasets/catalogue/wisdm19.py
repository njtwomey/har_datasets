"""WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (Weiss, Yoneda & Hayajneh, 2019)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue._signal import (
    ANTI_ALIAS_ABOVE,
    ANTI_ALIAS_CUTOFF,
    LOWPASS_PADLEN,
    grid_valid,
    interp_columns,
    lowpass,
    runs,
)
from har_datasets.datasets.registry import register

FS = 20.0

INFO = DatasetInfo(
    name="wisdm19",
    title="WISDM Smartphone and Smartwatch Activity and Biometrics Dataset",
    authors="Weiss, Yoneda & Hayajneh",
    year=2019,
    homepage="https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset",
    paper="https://doi.org/10.1109/ACCESS.2019.2940729",
    citation=(
        "@article{weiss2019smartphone, title={Smartphone and Smartwatch-Based Biometrics Using Activities of "
        "Daily Living}, author={Weiss, Gary M. and Yoneda, Kenichi and Hayajneh, Thaier}, journal={IEEE Access}, "
        "volume={7}, pages={133190--133202}, year={2019}, doi={10.1109/ACCESS.2019.2940729}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=51,
    channels=(
        *imu("pocket", modalities=("acc", "gyro")),
        *imu("wrist_dominant", modalities=("acc", "gyro")),
    ),
    labels={
        "A": "walking",
        "B": "jogging",
        "C": "stairs",
        "D": "sitting",
        "E": "standing",
        "F": "typing",
        "G": "brushing_teeth",
        "H": "eating_soup",
        "I": "eating_chips",
        "J": "eating_pasta",
        "K": "drinking",
        "L": "eating_sandwich",
        "M": "kicking_ball",
        "O": "playing_catch",
        "P": "dribbling",
        "Q": "writing",
        "R": "clapping",
        "S": "folding_laundry",
    },
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip",
            filename="wisdm19.zip",
            sha256="6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        ),
    ),
    description=(
        "51 subjects (ids 1600-1650) each performing 18 activities of daily living (ambulation, hand-oriented "
        "activities, eating, sports) for ~3 minutes. Accelerometer and gyroscope from a smartphone (Nexus 5/5X or "
        "Galaxy S5/S6) in the trouser pocket and an LG G Watch on the dominant wrist, nominally 20 Hz."
    ),
    notes=(
        "Units: accelerometer m/s^2 and gyroscope rad/s as documented (Android sensor frames, no conversion); "
        "verified empirically: median |acc| while sitting/standing is ~9.75 m/s^2 (phone) and ~9.78 m/s^2 (watch), "
        "static |gyro| ~0.02-0.04 rad/s. Accelerometers of both devices saturate at about +-2 g per axis "
        "(~19.6 m/s^2) during vigorous activities. "
        "Sessions: one per subject x activity (session meta 'activity_code' and 'segment'). The four streams are "
        "separate recordings: phone and watch timestamps are per-device uptime clocks (not Unix time, not "
        "comparable across devices, and reset between activities for some subjects), whereas accel and gyro of the "
        "same device share a clock. Phone and watch start/stop together for each activity (start-offset minus "
        "end-offset between devices is <0.2 s for most activities), so each device's streams are aligned at that "
        "device's accelerometer start for the activity. Native rates vary: phones record at ~20, ~25 or ~50 Hz "
        "(gyro ~25 Hz) depending on the subject. A stream recorded faster than "
        f"{ANTI_ALIAS_ABOVE * FS:g} Hz is first low-pass filtered against aliasing (4th-order zero-phase "
        f"Butterworth at {ANTI_ALIAS_CUTOFF * FS:g} Hz, within pieces between gaps > 1 s); without it, 8-27% of a "
        "50 Hz phone's power while walking or jogging lies above 10 Hz and would fold into the 0-10 Hz band for those "
        "subjects only. All four streams are then linearly resampled (np.interp) onto a uniform "
        f"{FS:g} Hz grid over their common interval. Gaps > 1 s in any stream split the "
        "session; shorter gaps are interpolated. "
        "Data issues handled: phone and watch files of subjects 1637-1640 are swapped in the archive (identified by "
        "the hand-motion variance during clapping, sampling rates and timestamp formats) and are swapped back; "
        "subject 1629's files contain each recording twice (deduplicated by timestamp); in subject 1649's watch "
        "data the last ~58 s of 'kicking' duplicate the first ~58 s of 'catch' after a 56 s gap (such samples "
        "are assigned to 'catch'; the gappy 'kicking' watch stream yields one 112 s and two short "
        "sessions); subject 1642's phone gyroscope 'eating pasta' was recorded at a different time from the "
        "phone accelerometer and has no "
        "overlap, so it is dropped. Subject x activity combinations missing from any of the four streams "
        "(17, mostly subjects 1616 and 1637-1644) are dropped. No official train/test split."
    ),
)

_DEVICES = ("phone", "watch")
_SENSORS = ("accel", "gyro")
_STREAMS = tuple((d, s) for d in _DEVICES for s in _SENSORS)  # matches channel order
#: subjects whose phone and watch files are swapped in the archive
_SWAPPED = frozenset({"1637", "1638", "1639", "1640"})
_MAX_GAP = 1.0  # seconds; larger gaps split a session
_MIN_LEN = 2.0  # seconds; shorter pieces are discarded
_FILE = re.compile(r"data_(\d+)_(accel|gyro)_(phone|watch)\.txt$")


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=["subject", "activity", "t", "x", "y", "z"],
        comment=";",
        dtype={
            "subject": str,
            "activity": str,
            "t": np.int64,
            "x": np.float64,
            "y": np.float64,
            "z": np.float64,
        },
        engine="c",
    )
    df = df.drop_duplicates(["t", "activity"])  # subject 1629: every recording appears twice
    # subject 1649's watch 'kicking' recording ends with a copy of the start of the next activity ('catch');
    # a timestamp claimed by several activities belongs to the later-listed (next) recording
    df = df.drop_duplicates("t", keep="last")
    return df.sort_values("t", kind="stable")


def _lowpass(t: np.ndarray, values: np.ndarray, fs: float) -> np.ndarray:
    """Anti-alias filter ``values`` (sampled at times ``t``, s) before resampling to ``fs``, if its rate needs it.

    A stream whose median rate is above ``ANTI_ALIAS_ABOVE * fs`` is low-pass filtered at ``ANTI_ALIAS_CUTOFF * fs``
    within each piece between gaps longer than ``_MAX_GAP`` (pieces too short for the filter's edge padding are left
    as they are); other streams are returned unchanged.
    """
    if len(t) < 2:
        return values
    native = 1.0 / float(np.median(np.diff(t)))
    if native <= ANTI_ALIAS_ABOVE * fs:
        return values
    out = values.astype(np.float64, copy=True)
    bounds = [0, *(np.flatnonzero(np.diff(t) > _MAX_GAP) + 1).tolist(), len(t)]
    for a, b in pairwise(bounds):
        if b - a > LOWPASS_PADLEN:
            out[a:b] = lowpass(values[a:b], ANTI_ALIAS_CUTOFF * fs, native)
    return out


@register
class WISDM19(DatasetBuilder):
    """Builder for WISDM 2019: one session per subject x activity, four streams resampled to 20 Hz."""

    info = INFO
    #: 2: anti-alias filtering of streams recorded faster than 30 Hz
    version = "2"

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield aligned, uniformly resampled phone + watch sessions from the raw text files."""
        files: dict[str, dict[tuple[str, str], Path]] = defaultdict(dict)
        for f in root.rglob("data_*_*_*.txt"):
            m = _FILE.search(f.name)
            if m:
                subject, sensor, device = m.groups()
                if subject in _SWAPPED:
                    device = "watch" if device == "phone" else "phone"
                files[subject][(device, sensor)] = f
        fs = self.info.fs
        for subject in sorted(files):
            if len(files[subject]) != len(_STREAMS):
                continue
            streams = {k: dict(tuple(_read(files[subject][k]).groupby("activity"))) for k in _STREAMS}
            for code in sorted(self.info.labels):
                if not all(code in streams[k] for k in _STREAMS):
                    continue
                times, values = [], []
                for device, sensor in _STREAMS:
                    origin = streams[(device, "accel")][code]["t"].iloc[0]
                    g = streams[(device, sensor)][code]
                    t = (g["t"].to_numpy() - origin) / 1e9
                    times.append(t)
                    values.append(_lowpass(t, g[["x", "y", "z"]].to_numpy(), fs))
                start = max(t[0] for t in times)
                stop = min(t[-1] for t in times)
                if stop - start < _MIN_LEN:
                    continue
                grid = start + np.arange(int(np.floor((stop - start) * fs)) + 1) / fs
                ok = np.logical_and.reduce([grid_valid(t, grid, _MAX_GAP) for t in times])
                data = np.column_stack([interp_columns(grid, t, v) for t, v in zip(times, values, strict=True)])
                # split at invalid grid points into contiguous runs
                for seg, (a, b) in enumerate(zip(*runs(ok), strict=True)):
                    if (b - a) / fs < _MIN_LEN:
                        continue
                    yield RawSession(
                        subject=subject,
                        data=data[a:b],
                        labels=np.full(b - a, code),
                        meta={"activity_code": code, "segment": str(seg)},
                    )
