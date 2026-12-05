"""HAR70+: activity recognition in older adults (Ustad et al., 2023)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from har_datasets.core.info import DatasetInfo, RemoteFile
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue import _ntnu
from har_datasets.datasets.registry import register

INFO = DatasetInfo(
    name="har70plus",
    title=(
        "Validation of an Activity Type Recognition Model Classifying Daily Physical Behavior in Older Adults: "
        "The HAR70+ Model"
    ),
    authors="Ustad et al.",
    year=2023,
    homepage="https://archive.ics.uci.edu/dataset/780/har70",
    paper="https://doi.org/10.3390/s23052368",
    citation=(
        "@article{ustad2023har70, title={Validation of an Activity Type Recognition Model Classifying Daily "
        "Physical Behavior in Older Adults: The HAR70+ Model}, author={Ustad, Astrid and Logacjov, Aleksej and "
        "Trolleb{\\o}, Stine {\\O}verengen and Thingstad, Pernille and Vereijken, Beatrix and Bach, Kerstin and "
        "Maroni, Nina Skj{\\ae}ret}, journal={Sensors}, volume={23}, number={5}, pages={2368}, year={2023}, "
        "doi={10.3390/s23052368}}"
    ),
    license="CC BY 4.0",
    fs=_ntnu.FS,
    n_subjects=18,
    channels=_ntnu.CHANNELS,
    labels={k: v for k, v in _ntnu.LABELS.items() if k in {"1", "3", "4", "5", "6", "7", "8"}},
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/780/har70.zip",
            filename="har70plus.zip",
            sha256="5db89b85c1a4f494f51fcc6661eb2ad41dd7efbc4799c776e794c56fb439e5c3",
        ),
    ),
    description=(
        "18 older adults (70-95 years, fit to frail, five using walking aids) recorded for about 40 minutes "
        "each in a semi-structured free-living protocol, annotated from chest-mounted camera video into 7 "
        "classes (walking, shuffling, stairs up/down, standing, sitting, lying). Two Axivity AX3 tri-axial "
        "accelerometers on the lower back and the right front thigh, 50 Hz."
    ),
    notes=(
        "Acceleration converted from g to m/s^2. "
        + _ntnu.AXES_NOTE
        + " "
        + _ntnu.SESSION_NOTE
        + " Raw timestamps have millisecond jitter (19-21 ms steps), removed by the resampling. Static "
        "thigh norms are about 1.05-1.1 g for several subjects (uncalibrated sensors); values are left as "
        "published."
    ),
)


@register
class HAR70Plus(DatasetBuilder):
    """HAR70+ builder: one CSV per subject, split into gap-free 50 Hz sessions."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the sessions of every subject file found under ``root``."""
        for f in sorted(root.rglob("5[0-9][0-9].csv")):
            yield from _ntnu.sessions(f, subject=f.stem)
