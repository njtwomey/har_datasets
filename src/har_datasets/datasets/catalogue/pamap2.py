"""PAMAP2: Physical Activity Monitoring (Reiss & Stricker, 2012)."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register

FS = 100.0
#: (placement, first column of the IMU block) in the 54-column .dat files
_IMUS = (("wrist_dominant", 3), ("chest", 20), ("ankle_dominant", 37))
#: offsets within an IMU block, in channel order: acc +-16g (x3), gyro (x3), mag (x3), temperature.
#: Skipped: acc +-6g (offsets 4-6, saturates) and orientation (offsets 13-16, invalid).
_IMU_OFFSETS = (1, 2, 3, 7, 8, 9, 10, 11, 12, 0)
_HR_COL = 2
_MAX_GAP = int(FS)  # NaN runs up to 1 s are interpolated, longer ones split the session


def _channels() -> tuple[ChannelSpec, ...]:
    chans: list[ChannelSpec] = []
    for placement, _ in _IMUS:
        chans += imu(placement, modalities=("acc", "gyro", "mag"))
        chans.append(ChannelSpec(placement=placement, modality="temp", axis="value", unit="degC"))
    chans.append(ChannelSpec(placement="chest", modality="hr", axis="value", unit="bpm"))
    return tuple(chans)


INFO = DatasetInfo(
    name="pamap2",
    title="PAMAP2 Physical Activity Monitoring",
    authors="Reiss & Stricker",
    year=2012,
    homepage="https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring",
    paper="https://doi.org/10.1109/ISWC.2012.13",
    citation=(
        "@inproceedings{reiss2012introducing, title={Introducing a New Benchmarked Dataset for Activity "
        "Monitoring}, author={Reiss, Attila and Stricker, Didier}, booktitle={16th International Symposium "
        "on Wearable Computers (ISWC)}, pages={108--109}, year={2012}, organization={IEEE}, "
        "doi={10.1109/ISWC.2012.13}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=9,
    channels=_channels(),
    labels={
        "0": None,
        "1": "lying",
        "2": "sitting",
        "3": "standing",
        "4": "walking",
        "5": "running",
        "6": "cycling",
        "7": "nordic_walking",
        "9": "watching_tv",
        "10": "computer_work",
        "11": "car_driving",
        "12": "stairs_up",
        "13": "stairs_down",
        "16": "vacuuming",
        "17": "ironing",
        "18": "folding_laundry",
        "19": "house_cleaning",
        "20": "soccer",
        "24": "rope_jumping",
    },
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
            filename="pamap2.zip",
            sha256="76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352",
        ),
    ),
    description=(
        "9 subjects (1 female, 8 male) performing a 12-activity protocol plus 6 optional everyday, household "
        "and sport activities (18 in total). Three Colibri IMUs (3D acc, gyro, mag, temperature) on the "
        "dominant wrist, chest and dominant-side ankle at 100 Hz, plus a chest-strap heart-rate monitor (~9 Hz)."
    ),
    notes=(
        "Source units are already canonical (acc m/s^2, gyro rad/s, mag uT, temp degC, HR bpm); no conversion. "
        "Only the +-16g accelerometer is used; the +-6g accelerometer (saturates during running/jumping, not "
        "calibrated against the first) and the orientation columns (documented as invalid) are dropped. "
        "Placements: the hand IMU is worn over the dominant wrist (wrist_dominant) and the ankle IMU on the "
        "dominant side (ankle_dominant); subject 108 is left-handed, all others right-handed. Each .dat file "
        "(Protocol/ or Optional/) is one session (meta 'protocol': 'protocol' or 'optional'); a session would "
        "be split at timestamp jumps or IMU NaN runs longer than 1 s (meta 'part'), but none occur in the "
        "released files. IMU NaNs from wireless packet loss (runs of at most ~0.8 s) are linearly "
        "interpolated; leading/trailing rows with missing IMU data are trimmed. Heart rate (~9 Hz, NaN between "
        "readings) is linearly interpolated onto the 100 Hz grid and held constant at session edges. Activity 0 "
        "(transient/other) is unlabelled. Subject 109 has only ~85 s of protocol data (rope jumping) but ~32 min "
        "of optional data. The readme notes that aborted recordings were concatenated during transient "
        "(activity 0) periods, so unlabelled segments may contain undetectable discontinuities (visible as "
        "jumps in HR)."
    ),
)


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) indices of the True runs in ``mask``."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _fill(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs (edges held at the nearest valid value)."""
    bad = np.isnan(x)
    if bad.any():
        idx = np.arange(len(x))
        x = x.copy()
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _segments(t: np.ndarray, imu_data: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [start, stop) ranges without timestamp jumps or IMU NaN runs longer than 1 s."""
    n = len(t)
    keep = np.ones(n, dtype=bool)
    for col in imu_data.T:
        for s, e in zip(*_runs(np.isnan(col)), strict=True):
            if e - s > _MAX_GAP:
                keep[s:e] = False
    breaks = np.zeros(n, dtype=bool)
    breaks[1:] = np.abs(np.diff(t) - 1.0 / FS) > 0.5 / FS
    segs = []
    for s, e in zip(*_runs(keep), strict=True):
        cuts = [s, *(np.flatnonzero(breaks[s + 1 : e]) + s + 1).tolist(), e]
        for a, b in pairwise(cuts):
            # trim rows at the edges where any IMU channel is missing
            ok = np.flatnonzero(~np.isnan(imu_data[a:b]).any(axis=1))
            if len(ok):
                segs.append((a + int(ok[0]), a + int(ok[-1]) + 1))
    return segs


@register
class PAMAP2(DatasetBuilder):
    """Builder for PAMAP2; see ``INFO`` for provenance and notes."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one :class:`RawSession` per recording."""
        imu_cols = [base + off for _, base in _IMUS for off in _IMU_OFFSETS]
        files = sorted(root.rglob("subject1*.dat"), key=lambda p: (p.parent.name.lower() != "protocol", p.name))
        for f in files:
            protocol = "optional" if f.parent.name.lower() == "optional" else "protocol"
            subject = f.stem.removeprefix("subject")
            df = pd.read_csv(f, sep=" ", header=None, engine="c", usecols=[0, 1, _HR_COL, *imu_cols])
            t = df[0].to_numpy(np.float64)
            labels = df[1].to_numpy(np.int64)
            hr = df[_HR_COL].to_numpy(np.float64)
            imu_data = df[imu_cols].to_numpy(np.float64)
            del df
            for part, (s, e) in enumerate(_segments(t, imu_data)):
                seg_hr = hr[s:e]
                if np.isnan(seg_hr).all():
                    continue
                cols = [_fill(c) for c in imu_data[s:e].T] + [_fill(seg_hr)]
                yield RawSession(
                    subject=subject,
                    data=np.column_stack(cols),
                    labels=labels[s:e],
                    meta={"protocol": protocol, "part": str(part)},
                )
