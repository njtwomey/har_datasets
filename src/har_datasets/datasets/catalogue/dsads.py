"""Daily and Sports Activities (DSADS) dataset (Altun, Barshan & Tunçel, 2010; Barshan & Yüksek, 2014)."""

from __future__ import annotations

import io
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register

# Units in file order (torso, right arm, left arm, right leg, left leg); each has acc, gyro, mag x/y/z.
_PLACEMENTS = ("chest", "wrist_right", "wrist_left", "knee_right", "knee_left")
_SEGMENT_LEN = 125  # 5 s at 25 Hz
_N_SEGMENTS = 60
#: a segment boundary is a discontinuity when the jump across it is this many times larger than the
#: local sample-to-sample variation (median over channels). Steps inside segments never exceed ~3.4.
_BREAK_THRESHOLD = 3.5
_K = 4  # steps either side of a boundary used to estimate the local variation

INFO = DatasetInfo(
    name="dsads",
    title="Daily and Sports Activities",
    authors="Altun, Barshan & Tunçel",
    year=2010,
    homepage="https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities",
    paper="https://doi.org/10.1016/j.patcog.2010.04.019",
    citation=(
        "@article{altun2010comparative, title={Comparative study on classifying human activities with miniature "
        "inertial and magnetic sensors}, author={Altun, Kerem and Barshan, Billur and Tun{\\c{c}}el, Orkun}, "
        "journal={Pattern Recognition}, volume={43}, number={10}, pages={3605--3620}, year={2010}, "
        "doi={10.1016/j.patcog.2010.04.019}}\n"
        "@article{barshan2014recognizing, title={Recognizing daily and sports activities in two open source "
        "machine learning environments using body-worn sensor units}, author={Barshan, Billur and "
        'Y{\\"u}ksek, Murat Cihan}, journal={The Computer Journal}, volume={57}, number={11}, '
        "pages={1649--1667}, year={2014}, doi={10.1093/comjnl/bxt075}}"
    ),
    license="CC BY 4.0",
    fs=25.0,
    n_subjects=8,
    channels=tuple(ch for p in _PLACEMENTS for ch in imu(p, units={"mag": "a.u."})),
    labels={
        "a01": "sitting",
        "a02": "standing",
        "a03": "lying_back",
        "a04": "lying_side",
        "a05": "stairs_up",
        "a06": "stairs_down",
        "a07": "elevator_standing",
        "a08": "elevator_moving",
        "a09": "walking",
        "a10": "walking_treadmill",
        "a11": "walking_treadmill_incline",
        "a12": "running_treadmill",
        "a13": "stepper",
        "a14": "cross_trainer",
        "a15": "exercise_bike_horizontal",
        "a16": "exercise_bike_vertical",
        "a17": "rowing",
        "a18": "jumping",
        "a19": "basketball",
    },
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip",
            filename="dsads.zip",
            sha256="f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e",
        ),
    ),
    description=(
        "8 subjects (4 female, 4 male, aged 20-30) each perform 19 daily and sports activities for 5 minutes. "
        "Five Xsens MTx units (accelerometer, gyroscope, magnetometer) on the chest, both wrists and the outer "
        "side of both knees, sampled at 25 Hz."
    ),
    notes=(
        "Units: accelerometer already in m/s^2 and gyroscope in rad/s (Xsens MTx calibrated output; verified: "
        "median acc norm during sitting/standing/lying is 9.8 m/s^2, static |gyro| < 0.1 rad/s). The magnetometer "
        "is Xsens' output normalised to the local earth field at calibration (norm ~0.7-1.0), so it is kept "
        "as-is with unit 'a.u.'. Placements: the UCI page names the units torso (T), right/left arm (RA/LA) and "
        "right/left leg (RL/LL); the papers place them on the chest, the wrists and the outer side of the knees. "
        "Axes are the sensor frames of each unit. The raw data is distributed as 60 five-second segments "
        "(s01-s60) per subject and activity; consecutive segments are joined into one session unless the jump "
        "across their boundary is anomalous relative to the local sample-to-sample variation (more than "
        f"{_BREAK_THRESHOLD}x; no within-segment step exceeds ~3.4x), in which case a new session starts. 107 of "
        "the 152 subject/activity recordings are fully continuous and become a single 5-minute session. Stairs "
        "up/down (a05, a06) are heavily fragmented (for subjects 1 and 6 every boundary is discontinuous, so the "
        "segments are not consecutive), as are, to a lesser extent, stepper (a13), jumping (a18, subject 6) and "
        "moving in the elevator (a08). Session meta: activity_file (aXX) and segments (first-last segment file). "
        "'Walking' was in a parking lot; treadmill walking at 4 km/h flat and 15 deg incline; treadmill running at "
        "8 km/h; elevator_standing/elevator_moving are standing still / moving around in an elevator."
    ),
)


def _read_segments(files: list[Path]) -> np.ndarray:
    """Read the segment files (comma-separated, no header) into an array of shape (n_files, 125, 45)."""
    text = "".join(f.read_text().rstrip("\n") + "\n" for f in files)
    data = pd.read_csv(io.StringIO(text), header=None, engine="c", dtype=np.float64).to_numpy()
    return data.reshape(len(files), _SEGMENT_LEN, -1)


def _boundary_scores(segments: np.ndarray) -> np.ndarray:
    """Jump across each segment boundary relative to the local sample-to-sample variation."""
    flat = segments.reshape(-1, segments.shape[-1])
    d = np.abs(np.diff(flat, axis=0))  # d[t - 1] = |x[t] - x[t - 1]|
    t = _SEGMENT_LEN * np.arange(1, len(segments))
    step = d[t - 1]
    offsets = np.r_[np.arange(-_K - 1, -1), np.arange(0, _K)]
    local = np.median(d[t[:, None] + offsets[None, :]], axis=1)
    scores: np.ndarray = np.median(step / (local + 1e-6), axis=1)
    return scores


@register
class DSADS(DatasetBuilder):
    """Builder for the Daily and Sports Activities dataset."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield runs of consecutive 5 s segments per subject and activity, split at discontinuities."""
        base = next(p for p in root.rglob("a01") if p.is_dir()).parent
        seg_pattern = re.compile(r"s(\d+)\.txt$")
        for activity_dir in sorted(base.glob("a[0-9][0-9]")):
            activity = activity_dir.name
            for subject_dir in sorted(activity_dir.glob("p[0-9]*"), key=lambda p: int(p.name[1:])):
                numbered = [(m, f) for f in subject_dir.glob("s*.txt") if (m := seg_pattern.search(f.name))]
                files = [f for m, f in sorted(numbered, key=lambda mf: int(mf[0].group(1)))]
                if not files:
                    continue
                segments = _read_segments(files)
                breaks = np.flatnonzero(_boundary_scores(segments) > _BREAK_THRESHOLD) + 1
                for chunk in np.split(np.arange(len(files)), breaks):
                    data = segments[chunk].reshape(-1, segments.shape[-1])
                    first, last = files[chunk[0]].stem, files[chunk[-1]].stem
                    yield RawSession(
                        subject=subject_dir.name[1:],
                        data=data,
                        labels=np.full(len(data), activity),
                        meta={"activity_file": activity, "segments": f"{first}-{last}"},
                    )
