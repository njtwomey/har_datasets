"""UCI-HAR / HAPT: Smartphone-Based Recognition of Human Activities and Postural Transitions."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register

INFO = DatasetInfo(
    name="uci_har",
    title="Smartphone-Based Recognition of Human Activities and Postural Transitions (UCI-HAR / HAPT)",
    authors="Reyes-Ortiz, Anguita, Oneto & Parra",
    year=2016,
    homepage="https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions",
    paper="https://doi.org/10.1016/j.neucom.2015.07.085",
    citation=(
        "@inproceedings{anguita2013public, title={A Public Domain Dataset for Human Activity Recognition "
        "Using Smartphones}, author={Anguita, Davide and Ghio, Alessandro and Oneto, Luca and Parra, Xavier "
        "and Reyes-Ortiz, Jorge Luis}, booktitle={21st European Symposium on Artificial Neural Networks, "
        "Computational Intelligence and Machine Learning (ESANN)}, pages={437--442}, year={2013}}\n"
        "@article{reyesortiz2016transition, title={Transition-Aware Human Activity Recognition Using "
        "Smartphones}, author={Reyes-Ortiz, Jorge-L and Oneto, Luca and Samà, Albert and Parra, Xavier "
        "and Anguita, Davide}, journal={Neurocomputing}, volume={171}, pages={754--767}, year={2016}, "
        "doi={10.1016/j.neucom.2015.07.085}}"
    ),
    license="CC BY 4.0",
    fs=50.0,
    n_subjects=30,
    channels=tuple(imu("waist", modalities=("acc", "gyro"))),
    labels={
        "0": None,
        "1": "walking",
        "2": "stairs_up",
        "3": "stairs_down",
        "4": "sitting",
        "5": "standing",
        "6": "lying",
        "7": "stand_to_sit",
        "8": "sit_to_stand",
        "9": "sit_to_lie",
        "10": "lie_to_sit",
        "11": "stand_to_lie",
        "12": "lie_to_stand",
    },
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip",
            filename="uci_har.zip",
            sha256="4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09",
        ),
    ),
    splits={"default": ("2", "4", "9", "10", "12", "13", "18", "20", "24")},
    description=(
        "30 subjects (19-48 years) performing a scripted protocol of 6 basic activities (walking, stairs "
        "up/down, sitting, standing, lying) and the 6 postural transitions between the static postures. "
        "One Samsung Galaxy S II smartphone (accelerometer + gyroscope) worn on the waist, 50 Hz."
    ),
    notes=(
        "HAPT release (v2.1) of the classic UCI-HAR dataset; the raw continuous signals in RawData/ are used, "
        "not the pre-windowed 561-feature vectors. Accelerometer converted from g to m/s^2 (x 9.80665); "
        "gyroscope is already in rad/s. Axes are the phone's own device axes (no reorientation). One session "
        "per experiment (61 experiments; subject 10 has three, every other subject two); session meta: "
        "``experiment``. Label segments in labels.txt are 1-based, inclusive sample ranges; samples outside "
        "any segment (start/end of each recording and gaps between activities, ~27% of samples) are "
        "unlabelled. The phone accelerometer reads slightly high: median static norm is ~1.023 g "
        "(~10.0 m/s^2); values are left uncalibrated. The default split is the original UCI-HAR "
        "train/test partition (test subjects listed; verified against Test/subject_id_test.txt). The UCI "
        "repository licenses the data under CC BY 4.0, while the archive README additionally states that "
        "commercial use is prohibited."
    ),
)

_PATTERN = re.compile(r"acc_exp(\d+)_user(\d+)\.txt$")


def _read(path: Path) -> np.ndarray:
    return pd.read_csv(path, sep=" ", header=None, engine="c", dtype=np.float64).to_numpy()


@register
class UCIHAR(DatasetBuilder):
    """Builder for UCI HAR (HAPT raw signals); see ``INFO`` for provenance and notes."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one :class:`RawSession` per recording."""
        label_file = next(p for p in root.rglob("labels.txt") if p.parent.name == "RawData")
        raw = label_file.parent
        segments = pd.read_csv(
            label_file, sep=" ", header=None, names=["exp", "user", "act", "start", "end"], engine="c"
        )
        for acc_file in sorted(raw.glob("acc_exp*_user*.txt")):
            m = _PATTERN.search(acc_file.name)
            if not m:
                continue
            exp, user = int(m.group(1)), int(m.group(2))
            acc = _read(acc_file) * GRAVITY
            gyro = _read(raw / acc_file.name.replace("acc_", "gyro_", 1))
            n = min(len(acc), len(gyro))
            data = np.concatenate([acc[:n], gyro[:n]], axis=1)
            labels = np.zeros(n, dtype=np.int64)
            rows = segments.loc[segments["exp"] == exp, ["act", "start", "end"]]
            for act, start, end in rows.itertuples(index=False):
                labels[max(start - 1, 0) : min(end, n)] = act
            yield RawSession(subject=str(user), data=data, labels=labels, meta={"experiment": str(exp)})
