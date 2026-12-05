from __future__ import annotations

import numpy as np
import pytest

import har_datasets as hd


@pytest.mark.slow
@pytest.mark.parametrize("arch", ["fcn", "resnet", "deepconvlstm"])
def test_torch_models(windows, arch):
    pytest.importorskip("torch")
    from har_datasets.models.deep import TorchClassifier

    est = TorchClassifier(arch=arch, epochs=2, batch_size=64, accelerator="cpu", patience=10)
    est.fit(windows.X, windows.y)
    proba = est.predict_proba(windows.X[:10])
    assert proba.shape == (10, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-5)
    assert set(est.predict(windows.X)) <= set(windows.y)
    assert est.epochs_trained_ >= 1


@pytest.mark.slow
def test_torch_learns(windows):
    pytest.importorskip("torch")
    from har_datasets.models import BASELINES, build_model

    spec = BASELINES["fcn"].model_copy(
        update={"params": {**BASELINES["fcn"].params, "epochs": 10, "accelerator": "cpu"}}
    )
    res = hd.fit_evaluate(windows, build_model(spec), strategy="kfold-2")
    assert res.summary().loc["accuracy", "mean"] > 0.8
