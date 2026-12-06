from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from har_datasets import DatasetBuilder, DatasetInfo, RawSession, RemoteFile
from har_datasets.core.config import get_settings
from har_datasets.core.info import imu
from har_datasets.datasets.registry import _REGISTRY
from har_datasets.logging import disable_logging

SYNTH_INFO = DatasetInfo(
    name="synthetic",
    title="Synthetic test data",
    authors="Nobody",
    year=2026,
    homepage="https://example.org",
    citation="@misc{synthetic}",
    fs=50.0,
    n_subjects=4,
    channels=(*imu("wrist_right", modalities=("acc", "gyro")), *imu("chest", modalities=("acc",))),
    labels={"0": None, "1": "walking", "2": "sitting", "3": "running"},
    files=(RemoteFile(url="https://example.org/none.zip", filename="none.zip"),),
    splits={"default": ("3",)},
)

FREQ = {"1": 2.0, "2": 0.0, "3": 3.5}
AMP = {"1": 1.0, "2": 0.0, "3": 2.5}


class SyntheticBuilder(DatasetBuilder):
    """Class-dependent sinusoids plus gravity on one axis: learnable, deterministic."""

    info = SYNTH_INFO

    def download(self):
        return self.raw_dir

    def generate_sessions(self, root):
        rng = np.random.default_rng(0)
        fs = self.info.fs
        for subject in range(4):
            for trial in range(2):
                segments, labels = [], []
                for lab in ["1", "2", "0", "3", "2"]:
                    n = int(20 * fs)
                    t = np.arange(n) / fs
                    f = FREQ.get(lab, 0.5)
                    sig = AMP.get(lab, 0.3) * np.sin(2 * np.pi * f * t)[:, None] * (1 + 0.1 * subject)
                    data = sig + 0.05 * rng.standard_normal((n, 9))
                    data[:, 2] += 9.81
                    data[:, 8] += 9.81
                    segments.append(data)
                    labels += [lab] * n
                yield RawSession(
                    subject=str(subject), data=np.concatenate(segments), labels=labels, meta={"trial": str(trial)}
                )


#: SyntheticBuilder's dataset with a second task, the room of each 20 s segment (walking, sitting, unlabelled,
#: running, sitting): the activity's unlabelled stretch has a room, and the running stretch has none
TASKS_INFO = SYNTH_INFO.model_copy(
    update={"name": "synthetic_tasks", "tasks": {"location": {"h": "hall", "l": "lounge", "k": "kitchen", "-": None}}}
)
ROOMS = ["h", "l", "l", "-", "k"]


class MultiTaskBuilder(SyntheticBuilder):
    """The synthetic sessions with a ``location`` task next to the activity."""

    info = TASKS_INFO

    def generate_sessions(self, root):
        n = int(20 * self.info.fs)
        for raw in super().generate_sessions(root):
            yield replace(raw, tasks={"location": np.repeat(ROOMS, n)})


@pytest.fixture(scope="session", autouse=True)
def _register_synthetic():
    _REGISTRY["synthetic"] = SyntheticBuilder
    yield
    _REGISTRY.pop("synthetic", None)


@pytest.fixture(autouse=True)
def _quiet_logging():
    yield
    disable_logging()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An isolated data home, also set as HAR_DATA_HOME for code that uses the settings."""
    path = tmp_path / "home"
    monkeypatch.setenv("HAR_DATA_HOME", str(path))
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


@pytest.fixture
def dataset(home):
    return SyntheticBuilder(home=home).prepare()


@pytest.fixture
def windows(dataset):
    return dataset.window(2.0, 1.0)


@pytest.fixture
def multitask(home):
    """A dataset with two tasks: the activity (the target) and the room (``location``)."""
    return MultiTaskBuilder(home=home).prepare()
