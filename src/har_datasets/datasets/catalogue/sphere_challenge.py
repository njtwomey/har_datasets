"""SPHERE challenge: activity recognition with multimodal sensor data (Twomey et al., 2016).

Ten scripted recordings of a person going about a house (the SPHERE house in Bristol, UK) for about half an hour
each, made for the ECML-PKDD 2016 discovery challenge. Three kinds of sensor were recording:

* a tri-axial accelerometer on the dominant wrist, sending its packets over Bluetooth Low Energy to four wireless
  access points, which also report each packet's received signal strength (RSSI);
* RGB-D cameras in the hallway, kitchen and living room, of which only features are published: the 2D and 3D
  bounding box (and its centre) of the person in view;
* passive infrared (PIR) motion sensors in every room.

The accelerometer is a body-worn sensor of the built-in vocabulary; the others are not, and are declared here,
without changing the core vocabulary: importing this module registers the modalities (``rssi``, ``pir``,
``video_in_view``, ``video_2d``, ``video_3d``) and sites (nine rooms and four access points) it uses, with
:func:`~har_datasets.core.vocabulary.register_modality` and :func:`~har_datasets.core.vocabulary.register_site`.

Every stream has its own irregular clock. The builder puts them on one 20 Hz grid, with the rules in
:data:`INFO`'s notes: the accelerometer and video interpolated, RSSI interpolated with a floor value when no packet
arrives, PIR as 0/1 states, and the absence of a person from a camera's view as an explicit channel.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY, register_modality, register_site
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue._signal import grid_valid, interp_columns, runs
from har_datasets.datasets.registry import register

FS = 20.0
#: s; the longest gap between observations that is interpolated over (accelerometer, RSSI and video)
MAX_GAP = 1.0
#: s; pieces of a recording shorter than this (between accelerometer gaps) are dropped
MIN_LEN = 3.0
#: dBm; the RSSI of an access point that received no packet (the paper: values are no lower than -110 dBm)
RSSI_FLOOR = -110.0

#: room -> description; the PIR sensors and the room-location annotations use these names
ROOMS: dict[str, str] = {
    "bath": "room: bathroom",
    "bed1": "room: bedroom 1",
    "bed2": "room: bedroom 2",
    "hall": "room: hallway",
    "kitchen": "room: kitchen",
    "living": "room: living room",
    "stairs": "room: stairs",
    "study": "room: study",
    "toilet": "room: toilet",
}
#: access point column in acceleration.csv -> site
ACCESS_POINTS: dict[str, str] = {
    "Kitchen_AP": "kitchen_ap",
    "Lounge_AP": "lounge_ap",
    "Upstairs_AP": "upstairs_ap",
    "Study_AP": "study_ap",
}
#: camera (video_<camera>.csv) -> the room it is in
CAMERAS: dict[str, str] = {"hallway": "hall", "kitchen": "kitchen", "living_room": "living"}
#: published video feature -> (modality, axis)
VIDEO_FEATURES: dict[str, tuple[str, str]] = {
    "centre_2d_x": ("video_2d", "centre_x"),
    "centre_2d_y": ("video_2d", "centre_y"),
    "bb_2d_tl_x": ("video_2d", "tl_x"),
    "bb_2d_tl_y": ("video_2d", "tl_y"),
    "bb_2d_br_x": ("video_2d", "br_x"),
    "bb_2d_br_y": ("video_2d", "br_y"),
    "centre_3d_x": ("video_3d", "centre_x"),
    "centre_3d_y": ("video_3d", "centre_y"),
    "centre_3d_z": ("video_3d", "centre_z"),
    "bb_3d_flt_x": ("video_3d", "flt_x"),
    "bb_3d_flt_y": ("video_3d", "flt_y"),
    "bb_3d_flt_z": ("video_3d", "flt_z"),
    "bb_3d_brb_x": ("video_3d", "brb_x"),
    "bb_3d_brb_y": ("video_3d", "brb_y"),
    "bb_3d_brb_z": ("video_3d", "brb_z"),
}
_UNITS = {"video_2d": "px", "video_3d": "mm"}
#: native label of samples without a majority label (not annotated, or the annotators disagree)
NO_LABEL = "none"

register_modality(
    "rssi", "dBm", description="received signal strength of a wearable's radio packets at an access point"
)
register_modality("pir", "1", kind="binary", description="passive infrared motion sensor: 1 while it detects motion")
register_modality("video_in_view", "1", kind="binary", description="1 while a camera detects a person")
register_modality("video_2d", "px", description="a person's 2D bounding box in a camera image: centre and corners")
register_modality(
    "video_3d", "mm", description="a person's 3D bounding box from a depth camera, in its frame: centre and corners"
)
for _room, _description in ROOMS.items():
    register_site(_room, description=_description)
for _column, _site in ACCESS_POINTS.items():
    register_site(_site, description=f"wireless access point: {_column.removesuffix('_AP').lower()}")

#: SPHERE annotation -> canonical activity
LABELS: dict[str, str | None] = {
    "a_ascend": "stairs_up",
    "a_descend": "stairs_down",
    "a_jump": "jumping",
    "a_loadwalk": "walking_carrying",
    "a_walk": "walking",
    "p_bent": "bending",
    "p_kneel": "kneeling",
    "p_lie": "lying",
    "p_sit": "sitting",
    "p_squat": "squatting",
    "p_stand": "standing",
    "t_bend": "stand_to_bend",
    "t_kneel_stand": "kneel_to_stand",
    "t_lie_sit": "lie_to_sit",
    "t_sit_lie": "sit_to_lie",
    "t_sit_stand": "sit_to_stand",
    "t_stand_kneel": "stand_to_kneel",
    "t_stand_sit": "stand_to_sit",
    "t_straighten": "bend_to_stand",
    "t_turn": "turning",
    NO_LABEL: None,
}


def _channels() -> tuple[ChannelSpec, ...]:
    """Accelerometer, RSSI per access point, PIR per room, then per camera: in view, 2D and 3D features."""
    channels = imu("wrist_dominant", modalities=("acc",))
    channels += [ChannelSpec(placement=ap, modality="rssi", axis="value", unit="dBm") for ap in ACCESS_POINTS.values()]
    channels += [ChannelSpec(placement=room, modality="pir", axis="value", unit="1") for room in ROOMS]
    for room in CAMERAS.values():
        channels.append(ChannelSpec(placement=room, modality="video_in_view", axis="value", unit="1"))
        channels += [
            ChannelSpec(placement=room, modality=m, axis=a, unit=_UNITS[m]) for m, a in VIDEO_FEATURES.values()
        ]
    return tuple(channels)


_CITATION = (
    "@article{twomey2016sphere, title={The {SPHERE} Challenge: Activity Recognition with Multimodal Sensor Data}, "
    "author={Twomey, Niall and Diethe, Tom and Kull, Meelis and Song, Hao and Camplani, Massimo and Hannuna, Sion "
    "and Fafoutis, Xenofon and Zhu, Ni and Woznowski, Pete and Flach, Peter and Craddock, Ian}, "
    "journal={arXiv preprint arXiv:1603.00797}, year={2016}}"
)

INFO = DatasetInfo(
    name="sphere_challenge",
    title="SPHERE Challenge: Activity Recognition with Multimodal Sensor Data",
    authors="Twomey et al.",
    year=2016,
    homepage="https://data.bris.ac.uk/data/dataset/8gccwpx47rav19vk8x4xapcog",
    paper="https://arxiv.org/abs/1603.00797",
    citation=_CITATION,
    license="Non-Commercial Government Licence for public sector information",
    fs=FS,
    n_subjects=10,
    channels=_channels(),
    labels=LABELS,
    tasks={"location": {**{room: room for room in ROOMS}, NO_LABEL: None}},
    files=(
        RemoteFile(
            url="https://data.bris.ac.uk/datasets/8gccwpx47rav19vk8x4xapcog/train.zip",
            filename="train.zip",
            sha256="77c3e16f893bc7e390bdcb0e573701af6b614c3f3b451b398ebbc7c243fd8355",
        ),
    ),
    description=(
        "The labelled training set of the SPHERE challenge (ECML-PKDD 2016): 10 recordings of 24 to 31 minutes, "
        "each of one participant following a script of daily activities through a two-storey house (the SPHERE "
        "house, Bristol). Sensors: a tri-axial accelerometer on the dominant wrist (20 Hz, +-8 g) whose packets "
        "reach four wireless access points that report their signal strength (RSSI, dBm); RGB-D cameras in the "
        "hallway, kitchen and living room, published only as the person's 2D bounding box (pixels) and 3D "
        "bounding box (mm, camera frame) with their centres, at about 30 frames per second while someone is in "
        "view; and PIR motion sensors in all nine rooms (activation intervals). 20 activities (5 ambulation, "
        "6 postures, 9 transitions) annotated by one or two of 12 annotators, and the room the participant is in "
        "(task 'location'). Every stream is put on a common 20 Hz grid. The modalities and sites that are not "
        "worn are registered by the dataset module (see the notes)."
    ),
    notes=(
        "Source: train.zip of the data.bris release (DOI 10.5523/bris.8gccwpx47rav19vk8x4xapcog), sequences "
        "00001-00010; the unlabelled test set is not used. Each sequence is treated as one subject (subjects 1-10, "
        "session meta 'sequence'); the release does not say whether sequences share participants. Timestamps are "
        "seconds from the start of each sequence and are irregular: accelerometer packets arrive about every "
        "50 ms with jitter and gaps (missing packets), video frames about every 31 ms only while a person is "
        "detected, PIR as on/off intervals. "
        "Grid: every stream is sampled at multiples of 1/20 s from the start of the sequence. "
        "Accelerometer: converted from g to m/s^2 (x 9.80665) and linearly interpolated onto the grid between "
        "packets at most 1 s apart; grid points inside a longer gap split the recording into pieces (meta 'part', "
        "'start' = seconds from the start of the sequence), and pieces shorter than 3 s are dropped. "
        "RSSI ('rssi' at sites kitchen_ap, lounge_ap, upstairs_ap, study_ap; from the Kitchen_AP, Lounge_AP, "
        "Upstairs_AP and Study_AP columns of acceleration.csv): linearly interpolated between packets the access "
        "point received at most 1 s apart; elsewhere (the access point received nothing) it is -110 dBm, the "
        "documented floor (observed values are -105 to -52 dBm). The access points changed between recordings: "
        "Lounge_AP reports only in sequences 1-5 and Study_AP only in 7-10 (sequence 6 has neither), so those "
        "channels are -110 dBm throughout the other sequences. "
        "Video ('video_2d' in px, 'video_3d' in mm, at the rooms of the cameras: hallway -> hall, kitchen, "
        "living_room -> living): each feature is linearly interpolated between detections at most 1 s apart. "
        "Elsewhere nobody is in view: 'video_in_view' is 0 and the features are 0; where a person is in view it is "
        "1. A detection more than 1 s from both neighbours is dropped. Axes: centre_x/centre_y and the top-left "
        "(tl) and bottom-right (br) corners of the 2D box; centre_x/y/z and the front-left-top (flt) and "
        "bottom-right-back (brb) corners of the 3D box. The paper describes 640 x 480 images, but the published 2D "
        "coordinates stay within 4-309 px horizontally and 4-235 px vertically, as for a 320 x 240 image. "
        "PIR ('pir' at each of the nine rooms): 1 inside a [start, end) activation interval of that room's sensor, "
        "else 0 (the paper warns the PIR sensors are noisy). "
        "Labels: annotations_<k>.csv holds annotator k's labels as [start, end) intervals (one or two annotators "
        "per sequence, listed in meta.json; meta 'annotators'). A grid point takes the label that more than half "
        "of the sequence's annotators gave it: with one annotator their label, with two only labels they agree "
        "on; disagreements and unannotated time are unlabelled ('none'). This is the per-sample version of the "
        "challenge's targets.csv (the mean over annotators per second) with a threshold of 0.5. The annotators "
        "agree on 74-87% of the time both annotated, mostly disagreeing at boundaries (turning vs standing, "
        "walking vs standing). Activities: a_ascend -> stairs_up, a_descend -> stairs_down, a_jump -> jumping, "
        "a_loadwalk (walking carrying a load) -> walking_carrying, a_walk -> walking, p_bent -> bending, "
        "p_kneel -> kneeling, p_lie -> lying, p_sit -> sitting, p_squat -> squatting, p_stand -> standing; the "
        "transitions t_bend -> stand_to_bend, t_straighten -> bend_to_stand, t_stand_kneel -> stand_to_kneel, "
        "t_kneel_stand -> kneel_to_stand, t_lie_sit -> lie_to_sit, t_sit_lie -> sit_to_lie, t_sit_stand -> "
        "sit_to_stand, t_stand_sit -> stand_to_sit, and t_turn (turning on the spot) -> turning, in the "
        "transition group as SPHERE classes it. "
        "Room location: a second task, 'location' (ds.task('location')): location_<k>.csv holds annotator k's "
        "[start, end) intervals of the room the participant is in, and a grid point takes the room more than half "
        "of the annotators gave it, by the same rule; classes are the room names (bath, bed1, bed2, hall, kitchen, "
        "living, stairs, study, toilet). No official split of the training data."
    ),
)


def _intervals(path: Path) -> pd.DataFrame:
    """An annotation file: [start, end) intervals with a name, sorted by start."""
    df = pd.read_csv(path, usecols=["start", "end", "name"])
    return df.sort_values("start", kind="stable").reset_index(drop=True)


def majority(annotations: Sequence[pd.DataFrame], t: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """The name more than half of the annotators gave each time in ``t`` (:data:`NO_LABEL` where none did).

    Every interval counts: where one annotator's intervals overlap, the interval that starts later gives the name
    for the time they share, and an enclosing interval's name holds again once a nested one ends. (The published
    files have no overlapping intervals.)

    Args:
        annotations: One table of [start, end) intervals (columns ``start``, ``end``, ``name``) per annotator.
        t: Times, in seconds.
        names: Every name the intervals may carry.

    Returns:
        One name per time.

    Raises:
        KeyError: If an interval carries a name not in ``names``.
    """
    index = {n: i for i, n in enumerate(names)}
    t = np.asarray(t, dtype=float)
    order = np.argsort(t, kind="stable")
    ts = t[order]
    codes = np.full((len(annotations), len(t)), -1, dtype=np.int64)
    for k, ann in enumerate(annotations):
        unknown = sorted(set(ann["name"]) - set(index))
        if unknown:
            raise KeyError(f"sphere_challenge: unknown annotation names {unknown}")
        painted = np.full(len(t), -1, dtype=np.int64)
        intervals = ann[["start", "end", "name"]].sort_values("start", kind="stable")
        for start, end, name in intervals.itertuples(index=False):
            painted[np.searchsorted(ts, start, side="left") : np.searchsorted(ts, end, side="left")] = index[name]
        codes[k, order] = painted
    out = np.full(len(t), len(names), dtype=np.int64)  # len(names): no majority
    for c in range(len(names)):
        out[2 * (codes == c).sum(axis=0) > len(annotations)] = c
    return np.array([*names, NO_LABEL])[out]


def interpolate(t: np.ndarray, values: np.ndarray, grid: np.ndarray, max_gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of irregular observations onto a grid, and where it is valid.

    Args:
        t: Observation times (s), increasing.
        values: ``(len(t), k)`` observations.
        grid: Times to interpolate at.
        max_gap: Grid points between two observations further apart than this are not valid.

    Returns:
        ``(len(grid), k)`` interpolated values (also where not valid) and the boolean validity of each grid point.
    """
    if len(t) < 2:
        return np.zeros((len(grid), values.shape[1])), np.zeros(len(grid), dtype=bool)
    return interp_columns(grid, t, values), grid_valid(t, grid, max_gap)


def _observations(df: pd.DataFrame, columns: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Times (increasing, without repeats) and values of a stream's rows where every column is present."""
    df = df.dropna(subset=list(columns)).sort_values("t", kind="stable").drop_duplicates("t")
    return df["t"].to_numpy(float), df[list(columns)].to_numpy(float)


def _pir(path: Path, grid: np.ndarray) -> np.ndarray:
    """``(len(grid), 9)``: 1 where a room's PIR sensor is active, else 0."""
    df = pd.read_csv(path, usecols=["start", "end", "name"])
    unknown = sorted(set(df["name"]) - set(ROOMS))
    if unknown:
        raise KeyError(f"sphere_challenge: PIR sensors in unknown rooms {unknown}")
    out = np.zeros((len(grid), len(ROOMS)))
    rooms = list(ROOMS)
    for start, end, name in df[["start", "end", "name"]].itertuples(index=False):  # by name: usecols keeps file order
        a, b = np.searchsorted(grid, start, side="left"), np.searchsorted(grid, end, side="left")
        out[a:b, rooms.index(name)] = 1.0
    return out


def _video(path: Path, grid: np.ndarray) -> np.ndarray:
    """``(len(grid), 16)``: in view (0/1), then the 15 features (0 while nobody is in view)."""
    t, values = _observations(pd.read_csv(path), list(VIDEO_FEATURES))
    out, valid = interpolate(t, values, grid, MAX_GAP)
    return np.column_stack([valid.astype(float), np.where(valid[:, None], out, 0.0)])


def grid_sequence(seq: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One sequence on the 20 Hz grid.

    Args:
        seq: A sequence directory (``train/00001``).

    Returns:
        The grid times (s), the data in :data:`INFO`'s channel order (finite where valid) and whether each grid point
        has accelerometer data (no gap longer than :data:`MAX_GAP`).
    """
    acc = pd.read_csv(seq / "acceleration.csv")
    t, xyz = _observations(acc, ["x", "y", "z"])
    grid = np.arange(np.ceil(t[0] * FS), np.floor(t[-1] * FS) + 1) / FS
    columns = [*interpolate(t, xyz * GRAVITY, grid, MAX_GAP)]
    acc_valid = columns.pop()
    for column in ACCESS_POINTS:
        if column in acc:
            tr, rssi = _observations(acc[["t", column]], [column])
            values, valid = interpolate(tr, rssi, grid, MAX_GAP)
            columns.append(np.where(valid[:, None], values, RSSI_FLOOR))
        else:
            columns.append(np.full((len(grid), 1), RSSI_FLOOR))
    columns.append(_pir(seq / "pir.csv", grid))
    columns += [_video(seq / f"video_{camera}.csv", grid) for camera in CAMERAS]
    return grid, np.column_stack(columns), acc_valid


def sequence_labels(seq: Path, grid: np.ndarray, kind: str = "annotations") -> np.ndarray:
    """Per grid point, the majority activity (``kind="annotations"``) or room (``kind="location"``) of a sequence."""
    files = sorted(seq.glob(f"{kind}_*.csv"))
    names = [n for n in LABELS if n != NO_LABEL] if kind == "annotations" else list(ROOMS)
    return majority([_intervals(f) for f in files], grid, names)


@register
class SphereChallenge(DatasetBuilder):
    """SPHERE challenge training set: wrist accelerometer, RSSI, video features and PIR on a 20 Hz grid."""

    info = INFO
    #: 2: PIR activations as [start, end) intervals, like the annotations
    version = "2"

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one session per piece of each sequence between accelerometer gaps longer than 1 s.

        Each session carries the activity (``labels``) and the room the participant is in (task ``location``).
        """
        sequences = sorted(p.parent for p in root.rglob("train/*/meta.json"))
        if not sequences:
            raise FileNotFoundError(f"sphere_challenge: no train/<sequence>/meta.json under {root}")
        for seq in sequences:
            annotators = len(json.loads((seq / "meta.json").read_text())["annotators"])
            grid, data, acc_valid = grid_sequence(seq)
            labels = sequence_labels(seq, grid)
            rooms = sequence_labels(seq, grid, "location")
            part = 0
            for a, b in zip(*runs(acc_valid), strict=True):
                if (b - a) / FS < MIN_LEN:
                    continue
                meta = {
                    "sequence": seq.name,
                    "part": str(part),
                    "start": f"{grid[a]:.2f}",
                    "annotators": str(annotators),
                }
                yield RawSession(
                    subject=str(int(seq.name)),
                    data=data[a:b],
                    labels=labels[a:b],
                    meta=meta,
                    tasks={"location": rooms[a:b]},
                )
                part += 1
