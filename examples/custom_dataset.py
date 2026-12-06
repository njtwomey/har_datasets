"""Adding a dataset: describe it with DatasetInfo, implement generate_sessions, register it.

This example fabricates a tiny dataset so it runs offline: ``uv run python examples/custom_dataset.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets import DatasetBuilder, DatasetInfo, RawSession, RemoteFile, imu, register

INFO = DatasetInfo(
    name="toy",
    title="A toy wrist accelerometer dataset",
    authors="You",
    year=2026,
    homepage="https://example.org/toy",
    citation="@misc{toy2026}",
    fs=25.0,
    n_subjects=3,
    channels=tuple(imu("wrist_left", modalities=("acc",))),
    labels={"w": "walking", "s": "sitting", "-": None},
    files=(RemoteFile(url="https://example.org/toy.zip", filename="toy.zip", sha256="0" * 64),),
)


@register
class Toy(DatasetBuilder):
    """Normally ``generate_sessions`` parses the files that ``download()`` extracted under ``root``."""

    info = INFO

    def download(self) -> Path:
        """Skip downloading for the example."""
        return self.raw_dir

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one session per subject with native labels."""
        rng = np.random.default_rng(0)
        for subject in ("a", "b", "c"):
            n = 25 * 60
            t = np.arange(n) / 25
            walking = t < 30
            acc = np.c_[np.sin(2 * np.pi * 2 * t) * walking, np.zeros(n), np.full(n, 9.81)]
            labels = np.where(walking, "w", "s")
            labels[:25] = "-"
            yield RawSession(subject=subject, data=acc + 0.1 * rng.standard_normal((n, 3)), labels=labels)


class CustomDatasetExample(BaseSettings):
    """Build and use the toy dataset."""

    model_config = SettingsConfigDict(cli_kebab_case=True)

    def cli_cmd(self) -> None:
        """Run the example."""
        hd.enable_logging("INFO")
        ds = hd.load("toy", force=True)
        print(ds, ds.class_durations().to_dict())
        w = ds.window(2.0, 1.0)
        print(
            hd.fit_evaluate(w, model=make_pipeline(StandardScaler(), LogisticRegression()), features="statistical")
            .summary()
            .round(3)
        )


if __name__ == "__main__":
    CliApp.run(CustomDatasetExample)
