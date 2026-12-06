from __future__ import annotations

import pytest

from har_datasets.core.channels import VECTOR_AXES, Vector, complete_vectors, find_vectors, split_channel


def test_split_channel():
    assert split_channel("wrist_right.acc.dx") == ("wrist_right.acc", "dx")
    assert split_channel("hr") == ("hr", "")


def test_vectors_are_grouped_by_sensor_in_order_of_first_appearance():
    names = [
        "chest.gyro.z",
        "wrist.acc.x",
        "chest.gyro.x",
        "wrist.acc.y",
        "wrist.acc.z",
        "chest.gyro.y",
        "chest.hr.value",
    ]
    found = find_vectors(names)
    assert [(v.sensor, v.indices) for v in found] == [("chest.gyro", [2, 5, 0]), ("wrist.acc", [1, 3, 4])]
    assert (found[0].placement, found[0].modality) == ("chest", "gyro")


def test_incomplete_vectors_and_derivative_axes():
    names = ["wrist.acc.x", "wrist.acc.y", "wrist.acc.z", "wrist.acc.dx", "wrist.acc.dz", "wrist.gyro.x"]
    found = find_vectors(names, VECTOR_AXES)
    assert [(v.sensor, v.axes, v.complete) for v in found] == [
        ("wrist.acc", ("x", "y", "z"), True),
        ("wrist.acc", ("dx", "dy", "dz"), False),
        ("wrist.gyro", ("x", "y", "z"), False),
    ]
    assert found[1].missing == ["dy"] and found[1].columns == (3, None, 4)
    with pytest.raises(ValueError, match=r"wrist.gyro lacks axes \['y', 'z'\]"):
        _ = found[2].indices
    assert [v.sensor for v in complete_vectors(names, axes=VECTOR_AXES)] == ["wrist.acc"]


def test_complete_vectors_of_some_modalities():
    names = [f"{p}.{m}.{a}" for p in ("wrist", "chest") for m in ("acc", "gyro") for a in "xyz"]
    assert [v.sensor for v in complete_vectors(names, ["gyro"])] == ["wrist.gyro", "chest.gyro"]
    assert complete_vectors(names, []) == []
    assert Vector("a.b", ("x",), (0,)).indices == [0]
