"""USC-HAD: USC Human Activity Dataset (Zhang & Sawchuk, 2012)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register

INFO = DatasetInfo(
    name="usc_had",
    title="USC-HAD: A Daily Activity Dataset for Ubiquitous Activity Recognition Using Wearable Sensors",
    authors="Zhang & Sawchuk",
    year=2012,
    homepage="https://sipi.usc.edu/had/",
    paper="https://doi.org/10.1145/2370216.2370438",
    citation=(
        "@inproceedings{zhang2012usc, title={USC-HAD: a daily activity dataset for ubiquitous activity "
        "recognition using wearable sensors}, author={Zhang, Mi and Sawchuk, Alexander A}, "
        "booktitle={Proceedings of the 2012 ACM Conference on Ubiquitous Computing}, pages={1036--1043}, year={2012}}"
    ),
    license="None stated",
    fs=100.0,
    n_subjects=14,
    channels=tuple(imu("hip_right", modalities=("acc", "gyro"))),
    labels={
        "1": "walking",
        "2": "walking_left",
        "3": "walking_right",
        "4": "stairs_up",
        "5": "stairs_down",
        "6": "running",
        "7": "jumping",
        "8": "sitting",
        "9": "standing",
        "10": "sleeping",
        "11": "elevator_up",
        "12": "elevator_down",
    },
    files=(
        RemoteFile(
            url="https://sipi.usc.edu/had/USC-HAD.zip",
            filename="usc_had.zip",
            sha256="7b9c1ff39aa5a7055656aa2dbdbb17283a9f1abcf467a8605ec5315b67111341",
        ),
    ),
    description=(
        "14 subjects, 12 activities, 5 trials each. One MotionNode IMU (accelerometer + gyroscope) on the "
        "front right hip at 100 Hz. Each trial is a separate file containing a single activity."
    ),
    notes=(
        "Licence: none is stated, neither on the homepage nor in the archive's Readme.txt; the homepage asks "
        "users to refer to the paper, so cite it, and ask the authors before redistributing the data. "
        "Accelerometer converted from g to m/s^2 and gyroscope from deg/s to rad/s. Sensor axes: x along "
        "gravity, y along the walking direction, z perpendicular to both. Each trial is one session "
        "(session meta: ``trial``)."
    ),
)


@register
class USCHAD(DatasetBuilder):
    """Builder for USC-HAD: one session per trial file."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one session per ``Subject*/a<activity>t<trial>.mat`` file."""
        base = next(root.rglob("Subject1")).parent
        pattern = re.compile(r"a(\d+)t(\d+)\.mat$")
        for subject_dir in sorted(base.glob("Subject*"), key=lambda p: int(p.name[7:])):
            subject = subject_dir.name[7:]
            for f in sorted(subject_dir.glob("a*t*.mat")):
                m = pattern.search(f.name)
                if not m:
                    continue
                readings = loadmat(f)["sensor_readings"].astype(np.float64)
                data = np.concatenate([readings[:, :3] * GRAVITY, np.deg2rad(readings[:, 3:6])], axis=1)
                yield RawSession(
                    subject=subject, data=data, labels=np.full(len(data), m.group(1)), meta={"trial": m.group(2)}
                )
