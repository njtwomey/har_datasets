from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from har_datasets.core.dataset import HARDataset, Session
from har_datasets.core.info import imu
from har_datasets.flows import AddJerk, AddMagnitude, Exclude, Lowpass
from har_datasets.transforms import add_tilt, vertical_horizontal
from har_datasets.transforms.orientation import (
    Alignment,
    align,
    cube_rotations,
    gyro_agreement,
    rotate,
    rotation_angle,
)


def test_vertical_horizontal_is_rotation_invariant(dataset):
    out = vertical_horizontal(dataset, keep=False)
    names = out.channel_names
    assert "chest.acc.vertical" in names and "chest.acc.horizontal" in names
    assert "chest.acc.x" not in names
    # rotate the accelerometer about a random axis: the derived channels should not change
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    acc = [dataset.channel_names.index(f"chest.acc.{a}") for a in "xyz"]
    data = dataset.sessions[0].data.copy()
    data[:, acc] = data[:, acc] @ rot.T
    rotated = replace(dataset, sessions=(replace(dataset.sessions[0], data=data), *dataset.sessions[1:]))
    again = vertical_horizontal(rotated, keep=False)
    i = names.index("chest.acc.vertical")
    np.testing.assert_allclose(again.sessions[0].data[:, i], out.sessions[0].data[:, i], atol=1e-3)


def test_tilt_channels(dataset):
    out = add_tilt(dataset)
    assert {"chest.tilt.pitch", "chest.tilt.roll"} <= set(out.channel_names)
    i = out.channel_names.index("chest.tilt.pitch")
    assert np.abs(out.sessions[0].data[:, i]).max() <= np.pi / 2 + 1e-6


# ---------------------------------------------------------------------------------------------------------------------
# Rotating and aligning devices
# ---------------------------------------------------------------------------------------------------------------------


def _rigid_body(seconds: float = 60.0, fs: float = 50.0, seed: int = 0) -> HARDataset:
    """A device turning freely: gravity and a magnetic field fixed in the world, seen from the device."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    w = sosfiltfilt(butter(2, 1.0, fs=fs, output="sos"), np.cumsum(rng.standard_normal((n, 3)), axis=0), axis=0)
    w = w / w.std()  # angular velocity in the device frame, rad/s
    orientation, steps = Rotation.identity(), []
    for k in range(n):
        steps.append(orientation)
        orientation = orientation * Rotation.from_rotvec(w[k] / fs)
    world_to_device = Rotation.concatenate(steps).inv()
    data = np.hstack([world_to_device.apply([0, 0, 9.81]), w, world_to_device.apply([20.0, 0, -40.0])])
    session = Session(subject="1", data=data.astype(np.float32), labels=np.zeros(n, dtype=np.int32))
    channels = tuple(imu("wrist", modalities=("acc", "gyro", "mag")))
    return HARDataset(name="rigid", fs=fs, channels=channels, classes=("walking",), sessions=(session,))


def _with_data(ds: HARDataset, data: np.ndarray) -> HARDataset:
    return replace(ds, sessions=(replace(ds.sessions[0], data=data.astype(np.float32)),))


def _cols(ds: HARDataset, modality: str, axes: str = "xyz") -> list[int]:
    prefix = "d" if len(axes) == 6 else ""
    return [ds.channel_names.index(f"wrist.{modality}.{prefix}{a}") for a in "xyz"]


def test_cube_rotations_are_the_24_axis_maps():
    rots = cube_rotations()
    assert rots.shape == (24, 3, 3)
    np.testing.assert_array_equal(rots[0], np.eye(3))
    assert np.allclose(np.linalg.det(rots), 1)
    assert len({r.tobytes() for r in rots}) == 24
    assert rotation_angle(rots[0]) == 0 and {round(rotation_angle(r)) for r in rots} == {0, 90, 120, 180}


def test_rotate_turns_every_vector_of_a_device_together():
    ds = _rigid_body(seconds=10)
    for step in [Lowpass(cutoff=2, modalities=["acc"], into="acc_lp"), AddJerk(modalities=["acc"]),
                 AddMagnitude(modalities=["acc"])]:  # fmt: skip
        ds = step(ds)
    r = Rotation.from_rotvec([0.3, -1.2, 0.8]).as_matrix()
    turned = rotate(ds, r)
    assert turned.channel_names == ds.channel_names
    before, after = ds.sessions[0].data.astype(np.float64), turned.sessions[0].data.astype(np.float64)
    for modality in ["acc", "gyro", "mag", "acc_lp"]:
        cols = _cols(ds, modality)
        np.testing.assert_allclose(after[:, cols], before[:, cols] @ r.T, atol=1e-3)
    jerk = [ds.channel_names.index(f"wrist.acc.d{a}") for a in "xyz"]
    np.testing.assert_allclose(after[:, jerk], before[:, jerk] @ r.T, atol=1e-2)
    norm = ds.channel_names.index("wrist.acc.norm")
    np.testing.assert_array_equal(after[:, norm], before[:, norm])
    # turning the device first and deriving afterwards gives the same channels
    derived_after = Lowpass(cutoff=2, modalities=["acc"], into="acc_lp")(rotate(_rigid_body(10), r))
    lp = _cols(ds, "acc_lp")
    np.testing.assert_allclose(derived_after.sessions[0].data[:, lp], after[:, lp], atol=1e-3)


def test_rotation_keeps_the_gyroscope_consistent():
    ds = _rigid_body()
    base = gyro_agreement(ds, "wrist", "mag")
    assert base > 0.95 and gyro_agreement(ds, "wrist", "acc") > 0.95
    r = Rotation.from_rotvec([0.3, -1.2, 0.8]).as_matrix()
    assert gyro_agreement(rotate(ds, r), "wrist", "mag") == pytest.approx(base, abs=1e-3)
    data = ds.sessions[0].data.astype(np.float64)
    mag, gyro, acc = _cols(ds, "mag"), _cols(ds, "gyro"), _cols(ds, "acc")
    only_mag = data.copy()
    only_mag[:, mag] = data[:, mag] @ r.T  # the magnetometer turned without the gyroscope
    assert gyro_agreement(_with_data(ds, only_mag), "wrist", "mag") < 0
    mirror = np.diag([1.0, 1.0, -1.0])
    mirrored = data.copy()
    for cols in (acc, gyro, mag):
        mirrored[:, cols] = data[:, cols] @ mirror.T
    assert gyro_agreement(_with_data(ds, mirrored), "wrist", "mag") < 0
    mirrored[:, gyro] = -mirrored[:, gyro]  # angular velocity is axial: under a mirror M it becomes det(M) M w
    assert gyro_agreement(_with_data(ds, mirrored), "wrist", "mag") == pytest.approx(base, abs=1e-3)


def test_rotate_refuses_mirrors_and_partial_vectors(dataset):
    with pytest.raises(ValueError, match="mirror"):
        rotate(dataset, np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError, match="orthonormal"):
        rotate(dataset, np.ones((3, 3)))
    with pytest.raises(ValueError, match="missing"):
        rotate(Exclude(axes=["z"])(dataset), np.eye(3))
    with pytest.raises(ValueError, match="No accelerometer"):
        rotate(dataset, np.eye(3), placements=["ankle"])
    chest_only = rotate(dataset, cube_rotations()[5], placements=["chest"])
    wrist = [i for i, c in enumerate(dataset.channels) if c.placement == "wrist_right"]
    np.testing.assert_array_equal(chest_only.sessions[0].data[:, wrist], dataset.sessions[0].data[:, wrist])


def _anisotropic(sessions: int = 6, n: int = 4000, seed: int = 0) -> HARDataset:
    """Sessions whose accelerometer and gyroscope share one distinctive (anisotropic, correlated) motion."""
    rng = np.random.default_rng(seed)
    mix_acc, mix_gyro = rng.standard_normal((3, 6)), rng.standard_normal((3, 6))
    skew = np.array([3.0, 2.0, 1.0, 0.7, 0.4, 0.2])
    out = []
    for k in range(sessions):
        z = rng.standard_normal((n, 6)) * skew
        acc = np.array([1.0, 2.0, 9.5]) + z @ mix_acc.T
        gyro = z @ mix_gyro.T
        out.append(Session(subject=str(k // 2), data=np.hstack([acc, gyro]).astype(np.float32),
                           labels=np.zeros(n, dtype=np.int32)))  # fmt: skip
    channels = tuple(imu("waist", modalities=("acc", "gyro")))
    return HARDataset(name="aniso", fs=50.0, channels=channels, classes=("walking",), sessions=tuple(out))


@pytest.mark.parametrize("kind", ["cube", "any"])
def test_align_undoes_random_rotations(kind):
    ds = _anisotropic()
    random = Alignment.random(ds, "session", kind, seed=3)
    assert len({r.tobytes() for r in random.rotations.values()}) > 1
    turned = random.apply(ds)
    tolerance = 0.5 if kind == "cube" else 3.0
    # to a reference: every session back in the reference's frame
    to_reference = align(turned, ds, by="session", rotations=kind)
    for key, r in random.rotations.items():
        assert rotation_angle(to_reference.rotations[key] @ r) < tolerance
    # without one: every session in the same frame (the frame of one of them)
    shared = align(turned, by="session", rotations=kind)
    composites = [shared.rotations[k] @ r for k, r in random.rotations.items()]
    assert max(rotation_angle(c @ composites[0].T) for c in composites) < 2 * tolerance
    table = shared.table()
    assert list(table.columns) == ["session", "placement", "samples", "angle", "axis", "before", "after"]
    assert (table["after"] <= table["before"] + 1e-9).all()
    back = shared.apply(turned)
    assert back.channel_names == ds.channel_names


def test_alignment_applies_alike_to_datasets_and_windows(dataset):
    for by in ["session", "subject", "dataset"]:
        random = Alignment.random(dataset, by, seed=2)
        a = random.apply(dataset).window(2.0, 1.0)
        b = random.apply(dataset.window(2.0, 1.0))
        np.testing.assert_allclose(a.X, b.X, atol=1e-4)
    undone = random.inverse().apply(random.apply(dataset))
    np.testing.assert_allclose(undone.sessions[1].data, dataset.sessions[1].data, atol=1e-4)
    with pytest.raises(ValueError, match="No rotation"):
        Alignment(by="session", rotations={}).apply(dataset)
    with pytest.raises(ValueError, match="No rotation for"):
        Alignment.random(dataset, "subject").apply(
            replace(dataset, sessions=tuple(replace(s, subject="someone else") for s in dataset.sessions))
        )
