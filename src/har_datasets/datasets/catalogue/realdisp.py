"""REALDISP: Realistic sensor displacement benchmark dataset (Baños et al., 2012)."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register

# Sensor order in the log files, mapped to placements.
_SENSORS = {
    "RLA": "forearm_right",
    "RUA": "upper_arm_right",
    "BACK": "upper_back",
    "LUA": "upper_arm_left",
    "LLA": "forearm_left",
    "RC": "shin_right",
    "RT": "thigh_right",
    "LT": "thigh_left",
    "LC": "shin_left",
}
_N_PER_SENSOR = 13  # acc xyz, gyro xyz, mag xyz, quaternion (4)
_LABEL_COL = 2 + _N_PER_SENSOR * len(_SENSORS)  # 119
#: acc, gyro and mag columns of every sensor (quaternions are skipped)
_DATA_COLS = [2 + _N_PER_SENSOR * k + j for k in range(len(_SENSORS)) for j in range(9)]

_ACTIVITIES = (
    "walking",
    "jogging",
    "running",
    "jumping",
    "jumping_front_back",
    "jumping_sideways",
    "jumping_jacks",
    "rope_jumping",
    "trunk_twist_arms_outstretched",
    "trunk_twist_elbows_bent",
    "waist_bends_forward",
    "waist_rotation",
    "waist_bends_opposite_hand",
    "reach_heels_backwards",
    "lateral_bend",
    "lateral_bend_arm_up",
    "forward_stretching",
    "trunk_lower_body_opposite_twist",
    "arms_lateral_elevation",
    "arms_frontal_elevation",
    "clapping",
    "arms_frontal_crossing",
    "shoulders_high_rotation",
    "shoulders_low_rotation",
    "arms_inner_rotation",
    "knees_to_breast",
    "heels_to_backside",
    "knees_bending",
    "knees_bending_forward",
    "rotation_on_knees",
    "rowing",
    "cross_trainer",
    "cycling",
)

FS = 50.0
#: segments shorter than this (aborted logger starts, all unlabelled) are dropped
_MIN_SESSION_S = 5.0
#: unlabelled data kept before the first and after the last labelled sample of a segment
_MARGIN_S = 10.0
#: NaN runs up to this long are linearly interpolated; longer ones split the session
_MAX_NAN_RUN_S = 1.0

INFO = DatasetInfo(
    name="realdisp",
    title="REALDISP: A benchmark dataset to evaluate sensor displacement in activity recognition",
    authors="Baños et al.",
    year=2012,
    homepage="https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset",
    paper="https://doi.org/10.1145/2370216.2370437",
    citation=(
        "@inproceedings{banos2012benchmark, title={A benchmark dataset to evaluate sensor displacement in "
        "activity recognition}, author={Banos, Oresti and Damas, Miguel and Pomares, Hector and Rojas, Ignacio "
        "and Toth, Mate Attila and Amft, Oliver}, booktitle={Proceedings of the 2012 ACM Conference on "
        "Ubiquitous Computing}, pages={1026--1035}, year={2012}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=17,
    channels=tuple(
        ch
        for placement in _SENSORS.values()
        for ch in imu(placement, modalities=("acc", "gyro", "mag"), units={"mag": "a.u."})
    ),
    labels={"0": None, **{str(i): a for i, a in enumerate(_ACTIVITIES, start=1)}},
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/305/realdisp+activity+recognition+dataset.zip",
            filename="realdisp.zip",
            sha256="41a8f5ee472058f8a469de53e8307e21ae92eda7604a1b04b3fc085a59ba5530",
        ),
    ),
    description=(
        "17 subjects performing 33 warm-up, fitness and cool-down exercises in a gym. Nine Xsens MTx IMUs "
        "(accelerometer, gyroscope, magnetometer) on both forearms, upper arms, thighs, calves (shins) and the "
        "upper back, sampled at 50 Hz, recorded under ideal, self and mutual (intentionally displaced) sensor "
        "placement."
    ),
    notes=(
        "Accelerometer (m/s^2) and gyroscope (rad/s) are stored in canonical units by the source and are not "
        "rescaled (median acc norm ~9.8 m/s^2 during unlabelled rest; the gyro predicts the rotation of the "
        "magnetometer vector via dm/dt = -w x m with r > 0.95 and scale ~0.9-1.0, confirming rad/s). The "
        "Xsens magnetometer is normalised to the local earth field (norm ~0.8), so mag channels are kept raw "
        "with unit 'a.u.'. Quaternions are dropped. Axes are the Xsens sensor frames, whose orientation on "
        "the body varies with placement. Sensor names map as RLA/LLA->forearm, RUA/LUA->upper_arm, "
        "RT/LT->thigh, RC/LC->shin (calf), BACK->upper_back. Scenarios (session meta 'scenario'): 'ideal' "
        "(sensors placed by the instructor), 'self' (three sensors placed by the subject), 'mutual' (4-7 "
        "sensors intentionally displaced; meta 'n_displaced'); only subjects 2, 5 and 15 have mutual "
        "recordings. For standard benchmarks use filter(where={'scenario': 'ideal'}). The timestamp resets to "
        "zero several times inside many log files (logger restarts; the signals are discontinuous there), so "
        "each log file is split at every non-increasing timestamp; each piece is one session (meta 'file', "
        "'segment'). Within a piece sampling is exactly 50 Hz. Pieces shorter than 5 s (aborted starts) or "
        "without any labelled sample are dropped, and each piece is cropped to 10 s before its first / after "
        "its last labelled sample (removes ~15 h of set-up/idle recording; unlabelled rest periods between "
        "exercises are kept). Three files contain only zeros for all sensors (subject6_self, subject13_self, "
        "subject15_mutual4; their label columns duplicate other files) and are skipped. subject15_mutual7 has "
        "one partially NaN row at a timestamp reset; NaN runs <= 1 s are interpolated and NaN rows at piece "
        "edges trimmed. Label 0 (no activity, between exercises) is unlabelled. Some recordings are incomplete: "
        "subject7_ideal has only ~2 min of labelled data (4 activities), subject6_ideal 21 activities, "
        "subject17_self 22 activities. No official train/test split."
    ),
)

_FILE_RE = re.compile(r"subject(\d+)_(ideal|self|mutual(\d+))\.log$")


def _finite_pieces(x: np.ndarray, max_run: int) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield (start, stop, data) pieces of ``x`` without non-finite rows.

    Non-finite runs of at most ``max_run`` rows inside a piece are linearly interpolated; longer runs
    split the piece, and non-finite rows at the piece edges are trimmed.
    """
    bad = ~np.isfinite(x).all(axis=1)
    if not bad.any():
        yield 0, len(x), x
        return
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(np.int8), 0]))
    starts, stops = edges[::2], edges[1::2]
    cuts = [(a, b) for a, b in zip(starts, stops, strict=True) if b - a > max_run]
    lo = 0
    for a, b in [*cuts, (len(x), len(x))]:
        seg_bad = bad[lo:a]
        good = np.flatnonzero(~seg_bad)
        if len(good):
            s, e = lo + good[0], lo + good[-1] + 1
            piece = x[s:e].copy()
            pb = bad[s:e]
            if pb.any():
                idx = np.arange(len(piece))
                for c in range(piece.shape[1]):
                    col = piece[:, c]
                    ok = np.isfinite(col)
                    if not ok.all():
                        col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
            yield s, e, piece
        lo = b


@register
class REALDISP(DatasetBuilder):
    """Builder for REALDISP: one session per contiguous, labelled piece of each log file."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield cropped, contiguous 50 Hz pieces of every non-corrupt ``subject*.log`` file."""
        files = []
        for f in root.rglob("subject*.log"):
            m = _FILE_RE.search(f.name)
            if m:
                files.append((int(m.group(1)), m.group(2), f, m))
        min_len = int(_MIN_SESSION_S * FS)
        max_run = int(_MAX_NAN_RUN_S * FS)
        margin = int(_MARGIN_S * FS)
        for subject, _, f, m in sorted(files, key=lambda t: (t[0], t[1])):
            df = pd.read_csv(f, sep="\t", header=None, engine="pyarrow", usecols=[0, 1, *_DATA_COLS, _LABEL_COL])
            a = df.to_numpy(np.float64)  # columns: sec, usec, *_DATA_COLS, label (positional)
            del df
            t = a[:, 0] + a[:, 1] * 1e-6
            data = a[:, 2:-1].astype(np.float32)
            labels = a[:, -1].astype(np.int64)
            del a
            if not np.any(data):  # corrupted file: every sensor value is zero
                continue
            scenario = "mutual" if m.group(3) else m.group(2)
            meta = {"scenario": scenario, "file": f.stem}
            if m.group(3):
                meta["n_displaced"] = m.group(3)
            # logger restarts: the timestamp jumps back (or repeats) -> new segment
            bounds = np.r_[0, np.flatnonzero(np.diff(t) <= 0) + 1, len(t)]
            for seg, (lo, hi) in enumerate(itertools.pairwise(bounds)):
                labelled = np.flatnonzero(labels[lo:hi] > 0)
                if len(labelled) == 0:  # no activity in this segment
                    continue
                # crop the long unlabelled set-up / tear-down stretches at the segment ends
                a, b = lo + max(0, labelled[0] - margin), lo + min(hi - lo, labelled[-1] + 1 + margin)
                for s, e, x in _finite_pieces(data[a:b], max_run):
                    if e - s < min_len:
                        continue
                    yield RawSession(
                        subject=subject,
                        data=x,
                        labels=labels[a + s : a + e],
                        meta={**meta, "segment": str(seg)},
                    )
