from __future__ import annotations

import numpy as np
import pytest

from har_datasets.transforms import normalise


@pytest.mark.parametrize("method", ["zscore", "robust", "minmax"])
def test_session_scope(dataset, method):
    out = normalise(dataset, method=method, scope="session")
    data = out.sessions[0].data
    if method == "zscore":
        np.testing.assert_allclose(data.mean(axis=0), 0, atol=1e-4)
        np.testing.assert_allclose(data.std(axis=0), 1, atol=1e-3)
    elif method == "robust":
        q25, median, q75 = np.percentile(data, [25, 50, 75], axis=0)
        np.testing.assert_allclose(median, 0, atol=1e-5)
        np.testing.assert_allclose(q75 - q25, 1, atol=1e-5)
    else:
        np.testing.assert_allclose(data.min(axis=0), 0, atol=1e-5)
        np.testing.assert_allclose(data.max(axis=0), 1, atol=1e-5)


def test_subject_scope_and_modalities(dataset):
    out = normalise(dataset, scope="subject", modalities=["gyro"])
    gyro = [i for i, c in enumerate(dataset.channels) if c.modality == "gyro"]
    acc = [i for i, c in enumerate(dataset.channels) if c.modality == "acc"]
    subject = dataset.sessions[0].subject
    pooled = np.concatenate([s.data[:, gyro] for s in out.sessions if s.subject == subject])
    np.testing.assert_allclose(pooled.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_array_equal(out.sessions[0].data[:, acc], dataset.sessions[0].data[:, acc])
