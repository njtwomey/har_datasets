"""HARTH: Human Activity Recognition Trondheim (Logacjov et al., 2021)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from har_datasets.core.info import DatasetInfo, RemoteFile
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue import _ntnu
from har_datasets.datasets.registry import register

INFO = DatasetInfo(
    name="harth",
    title="HARTH: A Human Activity Recognition Dataset for Machine Learning",
    authors="Logacjov et al.",
    year=2021,
    homepage="https://archive.ics.uci.edu/dataset/779/harth",
    paper="https://doi.org/10.3390/s21237853",
    citation=(
        "@article{logacjov2021harth, title={HARTH: A Human Activity Recognition Dataset for Machine Learning}, "
        "author={Logacjov, Aleksej and Bach, Kerstin and Kongsvold, Atle and B{\\aa}rdstu, Hilde Bremseth and "
        "Mork, Paul Jarle}, journal={Sensors}, volume={21}, number={23}, pages={7853}, year={2021}, "
        "doi={10.3390/s21237853}}"
    ),
    license="CC BY 4.0",
    fs=_ntnu.FS,
    n_subjects=22,
    channels=_ntnu.CHANNELS,
    labels=_ntnu.LABELS,
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/779/harth.zip",
            filename="harth.zip",
            sha256="2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a",
        ),
    ),
    description=(
        "22 adults recorded for about 2 hours each in free-living settings, annotated frame by frame from "
        "chest-mounted camera video into 12 classes (walking, running, shuffling, stairs up/down, standing, "
        "sitting, lying and four cycling variants). Two Axivity AX3 tri-axial accelerometers on the lower back "
        "and the right front thigh, 50 Hz."
    ),
    notes=(
        "Acceleration converted from g to m/s^2. "
        + _ntnu.AXES_NOTE
        + " "
        + _ntnu.SESSION_NOTE
        + " Subject S006 is stored at 100 Hz despite the documented 50 Hz; it is low-pass filtered (20 Hz, "
        "zero-phase Butterworth) and resampled to 50 Hz. Some files have extra index columns, which are "
        "ignored. Timestamps are anonymised (dates such as 2000-01-01), so only relative times are kept. "
        "Static back-sensor norms are low (about 0.75-0.85 g while sitting/lying) for a few subjects "
        "(S023, S024, S027, S029) and static thigh norms reach about 1.1 g for others, suggesting "
        "uncalibrated sensors; values are left as published. Cycling classes: sitting (13), standing on the "
        "pedals (14) and their inactive, not-pedalling variants (130, 140)."
    ),
)


@register
class HARTH(DatasetBuilder):
    """HARTH builder: one CSV per subject, split into gap-free 50 Hz sessions."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the sessions of every subject file found under ``root``."""
        for f in sorted(root.rglob("S0*.csv")):
            yield from _ntnu.sessions(f, subject=f.stem)
