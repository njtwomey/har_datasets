"""GOTOV: Human Physical Activity and Energy Expenditure Dataset on Older Individuals (Paraschiakos et al., 2020)."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

#: common output rate: the Equivital accelerometer's native rate, the lowest of the four accelerometers
FS = 25.6
#: GENEActiv native rate (600/7 Hz, the "85.7 Hz" device setting; the documentation says 83 or 88 Hz)
_GENEACTIV_FS = 600.0 / 7.0
_EQUIVITAL_FS = 25.6
#: device file suffix (lower-cased) -> placement, in channel order
_DEVICES = (
    ("geneactiv-ankle", "ankle_right"),
    ("geneactiv-wrist", "wrist_right"),
    ("geneactiv-chest", "chest_right"),
    ("equivital", "chest_left"),
)
_SUMMARY = "GOTOV_DataSummary.csv"

_BASE = "https://data.4tu.nl/file/f9bae0cd-ec4e-4cfb-aaa5-41bd1c5554ce"

INFO = DatasetInfo(
    name="gotov",
    title="GOTOV Human Physical Activity and Energy Expenditure Dataset on Older Individuals",
    authors="Paraschiakos et al.",
    year=2020,
    homepage="https://doi.org/10.4121/12716081",
    paper="https://doi.org/10.1007/s11257-020-09268-2",
    citation=(
        "@article{paraschiakos2020activity, title={Activity recognition using wearable sensors for tracking the "
        "elderly}, author={Paraschiakos, Stylianos and Cachucho, Ricardo and Moed, Matthijs and van Heemst, Diana "
        "and Mooijaart, Simon and Slagboom, Eline P. and Knobbe, Arno and Beekman, Marian}, journal={User Modeling "
        "and User-Adapted Interaction}, volume={30}, number={3}, pages={567--605}, year={2020}, "
        "doi={10.1007/s11257-020-09268-2}}"
    ),
    license="CC BY-NC-SA 4.0",
    fs=FS,
    n_subjects=28,
    channels=tuple(c for _, placement in _DEVICES for c in imu(placement, modalities=("acc",))),
    labels={
        "NA": None,
        "syncJumping": "jumping",
        "standing": "standing",
        "step": "stepping_up_down",
        "lyingDownLeft": "lying_left",
        "lyingDownRight": "lying_right",
        "sittingSofa": "watching_tv",
        "sittingCouch": "sitting_feet_up",
        "sittingChair": "computer_work",
        "walkingStairsUp": "stairs_up",
        "dishwashing": "washing_dishes",
        "stakingShelves": "stacking_shelves",
        "vacuumCleaning": "vacuuming",
        "walkingSlow": "walking_slow",
        "walkingNormal": "walking",
        "walkingFast": "walking_fast",
        "cycling": "cycling",
    },
    files=(
        RemoteFile(
            url=f"{_BASE}/ade8856c-6990-439f-9daa-9618db7fb260",
            filename="Activity_Measurements.zip",
            sha256="42507a5862f45f96f95325f450c65e40c391d5a5418cde9f0d845e5f4f6744bf",
        ),
        RemoteFile(
            url=f"{_BASE}/49743cfa-5bdd-4c13-8cc7-3c196d7e6bf0",
            filename=_SUMMARY,
            sha256="37ed44d81aa2f69e3a490a3be5f74f44e51cda16943e2639ce0ac9d6a5497c3f",
        ),
    ),
    description=(
        "35 healthy older adults (over 60, 21 male / 14 female, mean age 65.6) recorded at the Leiden University "
        "Medical Center during an approximately 1.5 h semi-naturalistic protocol of 16 activities, indoors and "
        "outdoors: synchronisation jumping, standing, stepping on a step, lying on the left and right side, "
        "sitting on a sofa (watching TV), on a couch with the feet up (reading) and on an office chair (computer "
        "work), climbing stairs, washing dishes, stacking shelves, vacuum cleaning, walking at slow, normal and "
        "fast pace, and cycling. A researcher recorded the start and end time of every activity, with at least "
        "1 min of (unlabelled) standing between activities. Three GENEActiv accelerometers (+-8 g) on the right "
        "ankle, right wrist and chest, and an Equivital chest belt (accelerometer, ECG, heart and breathing rate); "
        "COSMED K4b2 indirect calorimetry was also recorded."
    ),
    notes=(
        "Only Activity_Measurements.zip (v2, 2021-11-15) and GOTOV_DataSummary.csv are used; the COSMED "
        "energy-expenditure files and the Equivital physiological signals (ECG, heart/breathing rate, skin "
        "temperature, ...) are not loaded. Units: GENEActiv (g) and Equivital (mg) acceleration are converted "
        "to m/s^2. Median |acc| while standing is 9.74/9.92/9.77 m/s^2 (GENEActiv ankle/wrist/chest) but "
        "10.39 for the Equivital, whose static norm also depends on orientation (8.3 lying on the left side, "
        "11.4 lying on the right side): its y axis appears to carry an offset of about +1.7 m/s^2 "
        "(uncalibrated); values are left as published. Rates: the GENEActiv files are at 600/7 = 85.71 Hz "
        "(the GENEActiv '85.7 Hz' setting; the documentation says 83 or 88 Hz; timestamps are rounded to the "
        "ms, so intervals jitter between 4 and 15 ms) and the Equivital accelerometer is at 25.6 Hz "
        "(intervals 35-43 ms) inside a 256 Hz file. The authors synchronised the devices (jumping pattern) "
        "and trimmed them to a common start/end (UNIX ms timestamps). All four accelerometers are resampled "
        "onto one uniform 25.6 Hz grid over the common time range (the lowest native rate among them, so no "
        "channel is upsampled): GENEActiv signals are low-pass filtered (4th-order zero-phase Butterworth, "
        "10.24 Hz) on their native samples and then linearly interpolated at the grid times; the Equivital "
        "signal is only linearly interpolated (jitter removal). No recording has a gap longer than 43 ms, so "
        "each subject is one session. Labels come from the GENEActiv wrist file (the latest sample at or "
        "before each grid time); the label columns of the devices agree. Placements: the GENEActiv wrist and "
        "ankle units are documented as right wrist and right ankle; the GENEActiv chest unit and the "
        "Equivital module are on the same chest belt, on the participant's right and left of the sternum "
        "respectively according to Figure 1 of the dataset details PDF, hence chest_right and chest_left. "
        "Missing devices: only subjects with all four accelerometers are kept, 28 of 35. Dropped: GOTOV02, "
        "GOTOV04, GOTOV12, GOTOV19 and GOTOV23 (no GENEActiv chest), GOTOV03 (no GENEActiv chest or ankle "
        "file) and GOTOV09 (no Equivital). The files disagree with the device table in the details PDF and "
        "GOTOV_DataSummary.csv for GOTOV02 (ankle file present, listed as missing) and GOTOV03 (ankle listed, "
        "no file). GOTOV32's ankle file is named GENEACtiv-ankle.csv, so files are matched "
        "case-insensitively. Labelled time per subject and activity matches GOTOV_DataSummary.csv to within a "
        "few seconds, except that the recordings of GOTOV15, GOTOV18, GOTOV27 and GOTOV30 end early (during "
        "or before vacuum cleaning), so about 110 min of the walking, cycling, vacuuming and shelf-stacking "
        "time listed in the summary is absent from the released files; GOTOV05 has 22 s less standing and "
        "GOTOV31 30 s less stepping. Labelled total: 1111 min for the 28 subjects (summary: 1226 min; 1579 "
        "min for all 35). 9 kept subjects (GOTOV13, 14, 22, 24, 25, 26, 32, 34, 36) did no outdoor activities "
        "(walking, cycling) and GOTOV05 and GOTOV06 did not cycle. Labels: the two standing periods of the "
        "protocol (before and after stepping) share the label 'standing' (the summary CSV lists them as "
        "separate columns, hence 17 activity-time columns for 16 activities). All other time (rest standing "
        "between activities, transfers between locations, before and after the protocol) is 'NA' and "
        "unlabelled, about 62% of the recordings. syncJumping (light jumping with arm waving, used to "
        "synchronise the devices) maps to jumping, sittingSofa (watching TV, feet on the floor) to "
        "watching_tv, sittingChair (computer work on an office chair) to computer_work, sittingCouch (reading "
        "with the feet up on the couch) to sitting_feet_up, step (20 step-ups onto a step) to "
        "stepping_up_down and walkingNormal to walking. Session meta: sex, age, height_cm, weight_kg and bmi "
        "from GOTOV_DataSummary.csv. Licence CC BY-NC-SA 4.0 (non-commercial use only)."
    ),
)


def _find(subject_dir: Path, suffix: str) -> Path | None:
    """The subject's CSV whose lower-cased stem ends with ``suffix`` (file names are not consistently cased)."""
    hits = [f for f in subject_dir.glob("*.csv") if f.stem.lower().endswith(suffix)]
    return hits[0] if hits else None


def _read(path: Path, equivital: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Timestamps (ms), acceleration in m/s^2 (n x 3) and native labels of one device file."""
    label_col = "label" if equivital else "labels"
    df = pd.read_csv(
        path,
        usecols=["time", "x", "y", "z", label_col],
        dtype={"time": np.int64, "x": np.float64, "y": np.float64, "z": np.float64, label_col: str},
    )
    if equivital:  # the accelerometer columns are only filled at 25.6 Hz within the 256 Hz file
        df = df[df[["x", "y", "z"]].notna().all(axis=1)]
    t = df["time"].to_numpy(np.int64)
    acc = df[["x", "y", "z"]].to_numpy(np.float64) * (GRAVITY / 1000.0 if equivital else GRAVITY)
    labels = df[label_col].fillna("NA").to_numpy(str)
    return t, acc, labels


def _resample(t: np.ndarray, acc: np.ndarray, grid: np.ndarray, native_fs: float) -> np.ndarray:
    """Anti-alias (when downsampling) and linearly interpolate ``acc`` sampled at ``t`` onto ``grid``."""
    if native_fs > 1.5 * FS:
        sos = butter(4, 0.4 * FS, fs=native_fs, output="sos")
        acc = sosfiltfilt(sos, acc, axis=0)
    return np.column_stack([np.interp(grid, t, col) for col in acc.T])


def _subject_meta(root: Path) -> dict[str, dict[str, str]]:
    """Per-subject demographics from GOTOV_DataSummary.csv (empty if the file is missing)."""
    hits = sorted(root.rglob(_SUMMARY))
    if not hits:
        return {}
    sex = {"man": "male", "vrouw": "female"}
    with hits[0].open(newline="", encoding="utf-8") as fh:
        return {
            row["ID"]: {
                "sex": sex.get(row["gender"], row["gender"]),
                "age": row["age"],
                "height_cm": row["height"],
                "weight_kg": row["weight"],
                "bmi": row["bmi"],
            }
            for row in csv.DictReader(fh)
        }


@register
class GOTOV(DatasetBuilder):
    """GOTOV builder: one session per subject with all four accelerometers, resampled to a common 25.6 Hz grid."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one :class:`RawSession` per subject that has all four accelerometer files."""
        meta = _subject_meta(root)
        subject_dirs = sorted(d for d in root.rglob("GOTOV*") if d.is_dir() and "__MACOSX" not in d.parts)
        for d in subject_dirs:
            paths = [_find(d, suffix) for suffix, _ in _DEVICES]
            missing = [suffix for (suffix, _), p in zip(_DEVICES, paths, strict=True) if p is None]
            if missing:
                logger.info("gotov: skipping {} (no {})", d.name, ", ".join(missing))
                continue
            logger.debug("gotov: reading {}", d.name)
            devices = [
                _read(p, equivital=suffix == "equivital")
                for (suffix, _), p in zip(_DEVICES, paths, strict=True)
                if p is not None
            ]
            start = max(int(t[0]) for t, _, _ in devices)
            stop = min(int(t[-1]) for t, _, _ in devices)
            grid = start + np.arange(int((stop - start) * FS / 1000.0) + 1) * (1000.0 / FS)
            data = np.column_stack(
                [
                    _resample(t, acc, grid, _EQUIVITAL_FS if suffix == "equivital" else _GENEACTIV_FS)
                    for (suffix, _), (t, acc, _) in zip(_DEVICES, devices, strict=True)
                ]
            )
            t_wrist, _, lab_wrist = devices[1]
            idx = np.clip(np.searchsorted(t_wrist, grid, side="right") - 1, 0, len(t_wrist) - 1)
            labels = lab_wrist[idx]
            del devices
            yield RawSession(subject=d.name, data=data, labels=labels, meta=meta.get(d.name, {}))
