from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core.dataset import HARDataset
from har_datasets.flows import Align, Flow, Window


def test_orientation_steps(dataset):
    from har_datasets.flows import Align, RandomRotation, Rotate
    from har_datasets.transforms.orientation import cube_rotations

    flow = Flow(steps=[RandomRotation(seed=1, rotations="cube"), Align(rotations="cube")], window=Window(size=2.0))
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    once, again = RandomRotation(seed=1)(dataset), RandomRotation(seed=1)(dataset)
    other = RandomRotation(seed=2)(dataset)
    np.testing.assert_array_equal(once.sessions[0].data, again.sessions[0].data)
    assert not np.allclose(once.sessions[0].data, other.sessions[0].data)
    assert once.channel_names == dataset.channel_names
    r = cube_rotations()[4]
    turned = Rotate(rotation=r.tolist(), placements=["chest"])(dataset)
    chest = [dataset.channel_names.index(f"chest.acc.{a}") for a in "xyz"]
    np.testing.assert_allclose(turned.sessions[0].data[:, chest], dataset.sessions[0].data[:, chest] @ r.T, atol=1e-5)
    with pytest.raises(ValueError, match="mirror"):
        Rotate(rotation=[[1, 0, 0], [0, 1, 0], [0, 0, -1]])
    assert len(flow(dataset)) == len(dataset.window(2.0, 1.28))


def test_align_uses_every_sample(dataset):
    assert "samples" not in Align.model_fields
    with pytest.raises(ValueError, match="samples"):
        Align.model_validate({"kind": "align", "samples": "labelled"})
    a = Align()(dataset)
    unlabelled = replace_labels(dataset)
    np.testing.assert_allclose(Align()(unlabelled).sessions[0].data, a.sessions[0].data, atol=1e-6)


def replace_labels(ds: HARDataset) -> HARDataset:
    """The dataset with every sample unlabelled: an estimate from all samples does not change."""
    from dataclasses import replace

    return replace(ds, sessions=tuple(replace(s, labels=np.full(len(s), -1, np.int16)) for s in ds.sessions))
