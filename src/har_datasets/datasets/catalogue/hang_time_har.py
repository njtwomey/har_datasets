"""Hang-Time HAR: basketball activity recognition from a wrist-worn accelerometer (Hoelzemann et al., 2023)."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

FS = 50.0
_ACC_COLS = ["acc_x", "acc_y", "acc_z"]
_UNLABELLED = "not_labeled"

#: coarse-layer value -> phase; every other non-null coarse value is a drill
_PHASE_OF_COARSE = {"warmup": "warmup", "game": "game"}

#: subject -> (country, dominant hand, self-reported skill, gender, age), from meta.txt / paper Table 6.
#: Subject ids are "<watch id>_<eu|na>"; the same watches were reused in both studies, so e.g. 0846_eu and
#: 0846_na are different people.
_SUBJECTS: dict[str, tuple[str, str, str, str, int]] = {
    "e90f_eu": ("germany", "right", "expert", "male", 25),
    "b512_eu": ("germany", "right", "expert", "male", 39),
    "f2ad_eu": ("germany", "left", "expert", "male", 20),
    "4991_eu": ("germany", "right", "expert", "male", 28),
    "9bd4_eu": ("germany", "left", "expert", "male", 19),
    "2dd9_eu": ("germany", "right", "expert", "male", 34),
    "ac59_eu": ("germany", "right", "expert", "male", 29),
    "05d8_eu": ("germany", "right", "expert", "male", 19),
    "a0da_eu": ("germany", "right", "expert", "male", 20),
    "10f0_eu": ("germany", "right", "expert", "male", 35),
    "0846_eu": ("germany", "right", "novice", "male", 18),
    "4d70_eu": ("germany", "right", "expert", "male", 36),
    "ce9d_eu": ("germany", "right", "novice", "male", 25),
    "b512_na": ("usa", "right", "expert", "male", 27),
    "9bd4_na": ("usa", "right", "novice", "male", 26),
    "2dd9_na": ("usa", "right", "novice", "female", 24),
    "4d70_na": ("usa", "right", "expert", "male", 26),
    "c6f3_na": ("usa", "right", "novice", "male", 24),
    "f2ad_na": ("usa", "right", "expert", "male", 25),
    "a0da_na": ("usa", "right", "novice", "male", 28),
    "ac59_na": ("usa", "right", "expert", "male", 28),
    "10f0_na": ("usa", "right", "novice", "female", 27),
    "0846_na": ("usa", "right", "novice", "female", 30),
    "ce9d_na": ("usa", "right", "novice", "male", 24),
}
#: the one player who wore the watch on the non-dominant (left) wrist
_NONDOMINANT_WRIST = frozenset({"2dd9_na"})

INFO = DatasetInfo(
    name="hang_time_har",
    title="Hang-Time HAR: A Benchmark Dataset for Basketball Activity Recognition Using Wrist-Worn Inertial Sensors",
    authors="Hoelzemann et al.",
    year=2023,
    homepage="https://zenodo.org/records/7920485",
    paper="https://doi.org/10.3390/s23135879",
    citation=(
        "@article{hoelzemann2023hangtime, title={Hang-Time {HAR}: A Benchmark Dataset for Basketball Activity "
        "Recognition Using Wrist-Worn Inertial Sensors}, author={Hoelzemann, Alexander and Romero, Julia Lee and "
        "Bock, Marius and Van Laerhoven, Kristof and Lv, Qin}, journal={Sensors}, volume={23}, number={13}, "
        "pages={5879}, year={2023}, doi={10.3390/s23135879}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=24,
    channels=tuple(imu("wrist_dominant", modalities=("acc",))),
    labels={
        _UNLABELLED: None,
        # basketball layer
        "dribbling": "dribbling",
        "shot": "basketball_shot",
        "layup": "basketball_layup",
        "pass": "basketball_pass",
        "rebound": "basketball_rebound",
        # locomotion layer
        "sitting": "sitting",
        "standing": "standing",
        "walking": "walking",
        "running": "running",
        "jumping": "jumping",
    },
    files=(
        RemoteFile(
            url="https://zenodo.org/records/7920485/files/hangtime_har.zip?download=1",
            filename="hangtime_har.zip",
            sha256="3c7c80fccec5de2a6e770a534945f2aa7f6c47115ebedce9096a3686901382e9",
        ),
    ),
    description=(
        "24 basketball players (13 semi-professional players in Germany, 11 mostly graduate students in the USA; "
        "3 female, 21 male; aged 18-39) wearing a Bangle.js v1 smartwatch (3-axis accelerometer, +-8 g, 50 Hz) on "
        "the dominant wrist during one practice session each: warm-up, structured drills (sitting, standing, "
        "walking, running, dribbling, penalty/two-point/three-point shooting), a second warm-up and a 5-on-5 game. "
        "Annotated from two sideline video cameras on several label layers; the target here combines the "
        "basketball layer (dribbling, shot, layup, pass, rebound) with the locomotion layer (sitting, standing, "
        "walking, running, jumping). About 39 h recorded, about 28.8 h labelled."
    ),
    notes=(
        "Acceleration converted from g to m/s^2 (x 9.80665); median norm while sitting/standing is 0.99-1.04 g "
        "for every subject. Axes as documented: +x left, +y forward, +z up (viewed from above the watch face). "
        "Range +-8 g: about 0.01-0.07% of samples per subject are clipped at +-8 g (shots, layups, rebounds); "
        "values are left as published. "
        "Placement: the paper says the watch was fitted on the dominant wrist, so the channels are "
        "wrist_dominant; two German players (f2ad_eu, 9bd4_eu) are left-handed (watch on the left wrist, so "
        "their x axis is mirrored relative to right-handers; not flipped here), and 2dd9_na (right-handed) wore "
        "it on the left, non-dominant wrist by mistake (kept, as the authors did; session meta "
        "'watch_wrist' is 'nondominant' for this subject, 'dominant' otherwise). "
        "Subjects are '<watch id>_<eu|na>' as in the paper: watches were reused across the two studies, so "
        "0846_eu and 0846_na are different people; the 'subject' column of the CSVs (watch id only) is ignored. "
        "Timestamps were already resampled by the authors to an exact 50 Hz grid; no gaps or NaNs occur and no "
        "resampling is done here (sessions would be split at gaps > 1 s; none exist). "
        "Labels: each CSV has four layers. The target is the basketball layer where it is labelled, otherwise "
        "the locomotion layer, which is the merge used by the authors' own preprocessing "
        "(data_processing/data_creation.py). Basketball actions overlap almost entirely with locomotion "
        "'jumping' (shots, layups, rebounds) and with walking/running/standing (dribbling, passes), so after the "
        "merge 'jumping' keeps only ~0.03 h (jumps without a ball action); the authors drop it, it is kept here. "
        "'not_labeled' in both layers is unlabelled (rest breaks, between drills, occlusions; the paper notes it "
        "often contains walking, shooting or dribbling, i.e. a noisy NULL class). Locomotion labels are missing "
        "during the dribbling and shooting drills for some German players. "
        "Sessions: each player's recording is continuous, but it is split into phases from the coarse layer so "
        "that session meta 'phase' records warm-up vs drills vs game: 'warmup', 'drills' (coarse values sitting, "
        "standing, walking, running, jogging, dribbling, penalty_shots, penalty_shot, shot, pass, "
        "two_point_shots, three_point_shots; the singular/odd spellings occur in single files), 'game' and "
        "'break' (coarse not_labeled between two different phases, before the first or after the last; "
        "not_labeled pauses inside one phase, such as between drills or between the two German game halves, "
        "stay in that phase; breaks shorter than 1 s join the neighbouring phase). "
        "Typical order: break, warmup, drills, break, warmup, break, game, break. "
        "The in/out layer (on court vs bench during the game) is not used; benched players are usually "
        "labelled sitting/standing in the locomotion layer. Other session meta: country (germany/usa, FIBA vs "
        "NBA rules), dominant_hand, skill (self-reported novice/expert), gender, age. "
        "Totals: 39.4 h recorded, 28.75 h labelled; excluding 'break' sessions 5,033,097 labelled samples vs "
        "5,030,378 in the paper (the authors drop all coarse not_labeled rows, here pauses inside a phase are "
        "kept). "
        "The paper's benchmarks are LOSO on drills+warm-up and drills+warm-up -> game; there is no fixed "
        "subject split. The authors report weak generalisation from drills to games. meta.txt in the archive "
        "is not valid JSON (missing commas), so the subject table is hard-coded from it and the paper."
    ),
)


def _runs(values: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) ranges of equal consecutive values."""
    cuts = np.flatnonzero(values[1:] != values[:-1]) + 1
    bounds = [0, *cuts.tolist(), len(values)]
    return list(pairwise(bounds))


def _phases(coarse: np.ndarray) -> np.ndarray:
    """Per-sample phase (warmup/drills/game/break) from the coarse label layer."""
    phase = np.array([_PHASE_OF_COARSE.get(c, "drills") for c in coarse], dtype=object)
    phase[coarse == _UNLABELLED] = None
    runs = _runs(phase)
    for i, (s, e) in enumerate(runs):
        if phase[s] is not None:
            continue
        before = phase[runs[i - 1][0]] if i > 0 else None
        after = phase[runs[i + 1][0]] if i + 1 < len(runs) else None
        # pauses inside one phase stay in it; gaps between phases (or at the ends) are breaks
        phase[s:e] = before if before is not None and before == after else "break"
    # breaks shorter than 1 s (a few unannotated samples at a boundary) join the neighbouring phase
    runs = _runs(phase)
    for i, (s, e) in enumerate(runs):
        if phase[s] == "break" and e - s < FS and len(runs) > 1:
            j = i + 1 if i + 1 < len(runs) else i - 1
            phase[s:e] = phase[runs[j][0]]
    return phase


def _segments(t: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) ranges without timestamp gaps (> 1 s) or irregular steps."""
    dt = np.diff(t)
    bad = np.flatnonzero(np.abs(dt - 1.0 / FS) > 0.5 / FS)
    if len(bad) and (dt[bad] <= 1.0).any():
        logger.warning("hang_time_har: {} irregular timestamp steps <= 1 s left as is", int((dt[bad] <= 1.0).sum()))
    cuts = (bad[dt[bad] > 1.0] + 1).tolist()
    return list(pairwise([0, *cuts, len(t)]))


@register
class HangTimeHAR(DatasetBuilder):
    """Hang-Time HAR builder: one CSV per player, split into warm-up/drill/game/break sessions."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the phase sessions of every player CSV found under ``root``."""
        files = sorted(root.rglob("*_[en][ua].csv"))
        for f in files:
            subject = f.stem
            if subject not in _SUBJECTS:
                logger.warning("hang_time_har: skipping unknown file {}", f.name)
                continue
            country, hand, skill, gender, age = _SUBJECTS[subject]
            df = pd.read_csv(
                f,
                usecols=["timestamp", *_ACC_COLS, "coarse", "basketball", "locomotion"],
                dtype=dict.fromkeys(_ACC_COLS, np.float64),
                engine="pyarrow",
            )
            t = pd.to_datetime(df["timestamp"]).to_numpy().astype("datetime64[ns]").astype(np.int64) / 1e9
            acc = df[_ACC_COLS].to_numpy(np.float64) * GRAVITY
            basketball = df["basketball"].to_numpy(str)
            locomotion = df["locomotion"].to_numpy(str)
            labels = np.where(basketball != _UNLABELLED, basketball, locomotion)
            phase = _phases(df["coarse"].to_numpy(str))
            del df
            meta = {
                "country": country,
                "dominant_hand": hand,
                "watch_wrist": "nondominant" if subject in _NONDOMINANT_WRIST else "dominant",
                "skill": skill,
                "gender": gender,
                "age": str(age),
            }
            part = 0
            for s0, e0 in _segments(t):
                for s, e in _runs(phase[s0:e0]):
                    a, b = s0 + s, s0 + e
                    yield RawSession(
                        subject=subject,
                        data=acc[a:b],
                        labels=labels[a:b],
                        meta={**meta, "phase": str(phase[a]), "part": str(part)},
                    )
                    part += 1
