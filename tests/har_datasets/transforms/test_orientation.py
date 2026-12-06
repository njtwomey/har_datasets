from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from har_datasets.core.dataset import HARDataset, Session
from har_datasets.core.info import imu
from har_datasets.flows import AddJerk, AddMagnitude, Exclude, Lowpass, Rotate
from har_datasets.transforms import add_tilt, drop_unlabelled, make_windows, vertical_horizontal
from har_datasets.transforms.orientation import (
    Alignment,
    align,
    as_rotation,
    cube_rotations,
    gyro_agreement,
    rotate,
    rotation_angle,
    signatures,
)
from har_datasets.transforms.orientation import alignment as AL


def test_vertical_horizontal_is_rotation_invariant(dataset):
    out = vertical_horizontal(dataset, keep=False)
    names = out.channel_names
    assert "chest.acc.vertical" in names and "chest.acc.horizontal" in names
    assert "chest.acc.x" not in names
    # rotate the accelerometer about a random axis: the derived channels should not change
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    acc = [dataset.channel_names.index(f"wrist_right.acc.{a}") for a in "xyz"]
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


@pytest.mark.parametrize(("pitch", "roll"), [(0.0, 0.0), (0.4, 0.0), (0.0, -0.7), (-0.3, 1.1)])
def test_tilt_of_a_still_device(pitch, roll):
    # gravity seen from a device pitched and rolled: g (-sin p, cos p sin r, cos p cos r)
    g = 9.81 * np.array([-np.sin(pitch), np.cos(pitch) * np.sin(roll), np.cos(pitch) * np.cos(roll)])
    data = np.tile(g, (500, 1)).astype(np.float32)
    session = Session(subject="1", data=data, labels=np.zeros(500, dtype=np.int16))
    ds = HARDataset(name="still", fs=50.0, channels=tuple(imu("wrist", modalities=("acc",))), classes=("sitting",),
                    sessions=(session,))  # fmt: skip
    out = add_tilt(ds).sessions[0].data
    np.testing.assert_allclose(out[:, 3], pitch, atol=1e-5)
    np.testing.assert_allclose(out[:, 4], roll, atol=1e-5)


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


def _with_setup_periods(ds: HARDataset, turn: np.ndarray, *, labelled: bool) -> HARDataset:
    """``ds`` whose sessions begin with a quarter in another orientation (the device in the hand), unlabelled or not."""
    sessions = []
    for s in ds.sessions:
        data, labels, q = s.data.astype(np.float64), s.labels.copy(), len(s) // 4
        data[:q] = np.hstack([data[:q, :3] @ turn.T, data[:q, 3:] @ turn.T])
        if not labelled:
            labels[:q] = -1
        sessions.append(replace(s, data=data.astype(np.float32), labels=labels))
    return replace(ds, sessions=tuple(sessions))


def test_target_rotations_do_not_depend_on_its_labels():
    turn = Rotation.from_rotvec([0, 1.2, 0]).as_matrix()
    ds = _with_setup_periods(_anisotropic(sessions=4), turn, labelled=True)
    # the same signals, but session 3's set-up period is unlabelled (as annotations of a test subject might show)
    relabelled = replace(
        ds, sessions=(*ds.sessions[:3], _with_setup_periods(ds, np.eye(3), labelled=False).sessions[3])
    )
    for reference in (None, _anisotropic(sessions=2, seed=0)):
        a, b = align(ds, reference, by="session"), align(relabelled, reference, by="session")
        for key, r in a.rotations.items():
            np.testing.assert_array_equal(b.rotations[key], r)


def test_reference_labels_choose_its_samples():
    turn = Rotation.from_rotvec([0, 1.2, 0]).as_matrix()
    clean = _anisotropic()
    reference = _with_setup_periods(clean, turn, labelled=False)
    r = Rotation.from_rotvec([0.4, -0.9, 1.3]).as_matrix()
    target = rotate(clean, r)
    labelled = align(target, reference, by="dataset")  # samples="labelled": the reference's set-up periods left out
    every = align(target, reference, by="dataset", samples="all")
    (key,) = labelled.rotations
    assert rotation_angle(labelled.rotations[key] @ r) < 1.0
    assert rotation_angle(every.rotations[key] @ r) > 2.0


def test_signatures_and_align_on_windows():
    ds = _anisotropic(sessions=4, n=4000)  # 80 s per session: 2 s windows tile every sample
    w = ds.window(2.0, 2.0)
    for by in ("session", "subject", "dataset"):
        of_ds, of_windows = signatures(ds, by), signatures(w, by)
        assert of_ds.keys() == of_windows.keys()
        for key, s in of_ds.items():
            assert of_windows[key].n == s.n == sum(len(x) for x in ds.sessions) // len({k for k, _ in of_ds})
            for m in s.first:
                np.testing.assert_allclose(of_windows[key].first[m], s.first[m], rtol=1e-9)
            for pair in s.second:
                np.testing.assert_allclose(of_windows[key].second[pair], s.second[pair], rtol=1e-9)
    r = Rotation.from_rotvec([0.4, -0.9, 1.3]).as_matrix()
    found = align(rotate(w, r), w, by="dataset")  # the docstring's example: windows to windows
    (key,) = found.rotations
    assert rotation_angle(found.rotations[key] @ r) < 1.0
    shared = align(rotate(w, r), by="session")
    assert shared.layout is not None and not shared.layout.exact  # windows only bound their sessions' lengths
    shared.apply(rotate(w, r))


def test_alignment_by_session_refuses_other_sessions(dataset):
    alignment = align(dataset, by="session", rotations="cube")
    alignment.apply(dataset)  # the same sessions
    alignment.apply(dataset.window(2.0, 1.0))  # their windows
    alignment.inverse().apply(dataset)
    split = drop_unlabelled(dataset)  # each session cut in two around its unlabelled stretch: positions shift
    with pytest.raises(ValueError, match=r"estimated on other sessions \(8 sessions then, 16 now\)"):
        alignment.apply(split)
    of_split = align(split, by="session", rotations="cube")
    with pytest.raises(ValueError, match=r"session '0/0': 40.00 s long then, a window starting at 98.00 s now"):
        of_split.apply(dataset.window(2.0, 1.0))  # windows reaching past where the session now ends
    assert align(dataset, by="subject").layout is None  # subjects are known by name, not position


def test_rotations_at_printed_precision_are_accepted_and_made_exact(dataset):
    exact = Rotation.from_rotvec([0.3, -1.2, 0.8]).as_matrix()
    printed = np.round(exact, 4)  # as copied from a table or a paper
    r = as_rotation(printed)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(r, exact, atol=1e-4)
    turned = Rotate(rotation=printed.tolist())(dataset)  # the flow step accepts it, and turns by the exact rotation
    np.testing.assert_array_equal(turned.sessions[0].data, rotate(dataset, r).sessions[0].data)
    with pytest.raises(ValueError, match="orthonormal"):
        as_rotation(printed * 1.01)


def _random_moments(rng, blocks):
    """Moments as :meth:`Signature.moments` gives them: a unit direction and unit-norm covariance blocks."""
    direction = rng.standard_normal(3)
    covariances = []
    for _ in range(blocks):
        a = rng.standard_normal((3, 3))
        covariances.append(a @ a.T / np.linalg.norm(a @ a.T))
    return direction / np.linalg.norm(direction), covariances


def test_the_distance_is_a_quadratic_form_in_the_rotation():
    rng = np.random.default_rng(0)
    pairs = [(_random_moments(rng, k), _random_moments(rng, k)) for k in (3, 1, 3, 0)]  # placements may differ
    c, g, K = AL._quadratic(pairs)
    for i, (ref, target) in enumerate(pairs):
        for r in Rotation.random(5, random_state=i).as_matrix():
            quadratic = c[i] - 2 * g[i] @ r.ravel() - 2 * r.ravel() @ K[i] @ r.ravel()
            assert quadratic == pytest.approx(AL._distance(ref, target, r), abs=1e-12)


def _nelder_mead(ref, target, starts=3):
    """The estimator Newton's method replaced: Nelder-Mead on the rotation vector from the best cube rotations."""
    scores = np.array([AL._distance(ref, target, r) for r in cube_rotations()])
    best = int(scores.argmin())
    found, value = cube_rotations()[best], float(scores[best])
    for i in np.argsort(scores)[:starts].tolist():
        res = minimize(
            lambda v: AL._distance(ref, target, Rotation.from_rotvec(v).as_matrix()),
            Rotation.from_matrix(cube_rotations()[i]).as_rotvec(),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 2000},
        )
        if float(res.fun) < value:
            found, value = Rotation.from_rotvec(res.x).as_matrix(), float(res.fun)
    return found, value


def test_batched_rotation_estimates_match_nelder_mead():
    rng = np.random.default_rng(1)
    pairs = []
    for i in range(40):  # a reference and the same device turned (plus a little noise in its moments)
        direction, blocks = _random_moments(rng, 3)
        turn = Rotation.random(random_state=i).as_matrix().T
        noisy = [turn @ b @ turn.T + 0.02 * rng.standard_normal((3, 3)) for b in blocks]
        pairs.append(((direction, blocks), (turn @ direction + 0.02 * rng.standard_normal(3), noisy)))
    R, d = AL._estimate_rotations(pairs)
    for (ref, target), r, value in zip(pairs, R, d, strict=True):
        expected, expected_value = _nelder_mead(ref, target)
        assert value <= expected_value + 1e-9  # never worse
        assert rotation_angle(r.T @ expected) < 0.05  # degrees: the same rotation (within Nelder-Mead's tolerance)
        assert value == pytest.approx(AL._distance(ref, target, r), abs=1e-12)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    single, value = AL.estimate_rotation(*_signatures_of_two_devices())
    assert np.linalg.det(single) == pytest.approx(1.0) and value >= 0


def _signatures_of_two_devices():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((500, 6)) + np.array([0, 0, 9.8, 0, 0, 0])
    turn = Rotation.from_rotvec([0.3, -0.2, 1.0]).as_matrix()
    b = np.hstack([a[:, :3] @ turn.T, a[:, 3:] @ turn.T])
    return AL._signature_of({"acc": a[:, :3], "gyro": a[:, 3:]}), AL._signature_of({"acc": b[:, :3], "gyro": b[:, 3:]})


def test_window_signatures_match_group_by_group(dataset):
    w = make_windows(dataset, 2.0, 1.0, keep_unlabelled=True)
    X = w.X.copy()
    X[3, 0, 5] = np.nan  # a missing sample: left out of its window's sums
    w = replace(w, X=X)
    cols = {"acc": [w.channel_names.index(f"wrist_right.acc.{a}") for a in "xyz"]}
    cols["gyro"] = [w.channel_names.index(f"wrist_right.gyro.{a}") for a in "xyz"]
    for samples in ("all", "labelled"):
        got = signatures(w, "subject", placements=["wrist_right"], samples=samples)
        keys = np.asarray([str(s) for s in w.subjects])
        for g in sorted(set(keys)):  # the per-group computation the batched one replaced
            rows = np.flatnonzero(keys == g)
            if samples == "labelled" and (w.y[rows] != "").any():
                rows = rows[w.y[rows] != ""]
            expected = AL._signature_of(
                {m: w.X[np.ix_(rows, c)].transpose(0, 2, 1).reshape(-1, 3) for m, c in cols.items()}
            )
            sig = got[(g, "wrist_right")]
            assert sig.n == expected.n
            for m in cols:
                np.testing.assert_allclose(sig.first[m], expected.first[m], rtol=1e-10)
            for k in expected.second:
                np.testing.assert_allclose(sig.second[k], expected.second[k], rtol=1e-10)
