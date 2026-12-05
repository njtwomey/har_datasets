"""MHEALTH: mobile health dataset (Banos et al., 2014)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register

# Column indices in mHealth_subject<N>.log (0-based; 23 signals + label). The README labels columns
# 8-10/17-19 "gyro" and 11-13/20-22 "magnetometer", but the data show the two are swapped (see notes).
_CHEST_ACC = [0, 1, 2]
_CHEST_ECG = [3, 4]
_ANKLE_ACC, _ANKLE_MAG, _ANKLE_GYRO = [5, 6, 7], [8, 9, 10], [11, 12, 13]
_WRIST_ACC, _WRIST_MAG, _WRIST_GYRO = [14, 15, 16], [17, 18, 19], [20, 21, 22]
_LABEL = 23

INFO = DatasetInfo(
    name="mhealth",
    title="MHEALTH: Mobile Health Dataset",
    authors="Banos et al.",
    year=2014,
    homepage="https://archive.ics.uci.edu/dataset/319/mhealth+dataset",
    paper="https://doi.org/10.1007/978-3-319-13105-4_14",
    citation=(
        "@inproceedings{banos2014mhealthdroid, title={mHealthDroid: a novel framework for agile development of "
        "mobile health applications}, author={Banos, Oresti and Garcia, Rafael and Holgado-Terriza, Juan A and "
        "Damas, Miguel and Pomares, Hector and Rojas, Ignacio and Saez, Alejandro and Villalonga, Claudia}, "
        "booktitle={Ambient Assisted Living and Daily Activities (IWAAL 2014)}, series={Lecture Notes in Computer "
        "Science}, volume={8868}, pages={91--98}, publisher={Springer}, year={2014}}"
    ),
    license="CC BY 4.0",
    fs=50.0,
    n_subjects=10,
    channels=(
        *imu("chest", modalities=("acc",)),
        ChannelSpec(placement="chest", modality="ecg", axis="lead1", unit="mV"),
        ChannelSpec(placement="chest", modality="ecg", axis="lead2", unit="mV"),
        *imu("ankle_left", units={"mag": "a.u."}),
        *imu("wrist_right", units={"mag": "a.u."}),
    ),
    labels={
        "0": None,
        "1": "standing",
        "2": "sitting",
        "3": "lying",
        "4": "walking",
        "5": "stairs",
        "6": "waist_bends_forward",
        "7": "arms_frontal_elevation",
        "8": "knees_bending",
        "9": "cycling",
        "10": "jogging",
        "11": "running",
        "12": "jumping_front_back",
    },
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip",
            filename="mhealth.zip",
            sha256="16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0",
        ),
    ),
    description=(
        "10 subjects performing 12 activities (static postures, walking, stairs, cycling, jogging, running, "
        "jumping and three calisthenic exercises) out of the lab. Three Shimmer2 units at 50 Hz: chest "
        "(accelerometer + 2-lead ECG), right wrist and left ankle (accelerometer, gyroscope, magnetometer)."
    ),
    notes=(
        "One session per subject log file (no timestamps are provided; each file is treated as one continuous "
        "50 Hz recording; no NaNs present). About 75% of samples are the null class (label 0 -> unlabelled). "
        "Accelerometer is already in m/s^2 (static-posture median norm ~9.8 on all three sensors) and ECG in mV. "
        "GYRO/MAG COLUMNS ARE SWAPPED relative to the README: README columns 9-11/18-20 ('gyro') are constant "
        "during static postures, change with posture and have norm ~1, i.e. a normalised magnetic field; README "
        "columns 12-14/21-23 ('magnetometer') are ~0 at rest and, read as deg/s, predict the rotation of that "
        "field vector via dm/dt = -w x m (r ~ 0.9-0.97 for every subject/sensor). They are therefore loaded as "
        "gyroscope (converted deg/s -> rad/s) and magnetometer (left in the source's 'local' normalised units, "
        "unit 'a.u.') respectively. The kinematic fit suggests the deg/s scale may itself be off by up to ~1.5-2x "
        "for some sensors, so treat gyro magnitudes with care. The wrist sensor is described as on the "
        "'right lower arm' / 'right wrist'; placement wrist_right. Known issues: accelerometer axes clip at about "
        "+/-22 m/s^2 during vigorous activities; ankle gyro clips at about +/-363 deg/s (6.3 rad/s) in <0.1% "
        "of samples. Label 5 'climbing stairs' does not annotate direction -> 'stairs'. No official split."
    ),
)


@register
class MHEALTH(DatasetBuilder):
    """Builder for MHEALTH; see ``INFO`` for provenance and notes."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one :class:`RawSession` per recording."""
        files = sorted(root.rglob("mHealth_subject*.log"), key=lambda p: int(p.stem.removeprefix("mHealth_subject")))
        for f in files:
            subject = f.stem.removeprefix("mHealth_subject")
            raw = pd.read_csv(f, sep="\t", header=None, engine="c", dtype=np.float64).to_numpy()
            data = np.concatenate(
                [
                    raw[:, _CHEST_ACC],
                    raw[:, _CHEST_ECG],
                    raw[:, _ANKLE_ACC],
                    np.deg2rad(raw[:, _ANKLE_GYRO]),
                    raw[:, _ANKLE_MAG],
                    raw[:, _WRIST_ACC],
                    np.deg2rad(raw[:, _WRIST_GYRO]),
                    raw[:, _WRIST_MAG],
                ],
                axis=1,
            )
            labels = raw[:, _LABEL].astype(np.int64)
            yield RawSession(subject=subject, data=data, labels=labels)
