from __future__ import annotations

import numpy as np
import pytest


def test_autoencoder_features_roundtrip(windows, tmp_path):
    pytest.importorskip("torch")
    import har_datasets as hd
    from har_datasets.models.deep import ConvAutoencoderFeatures

    ae = ConvAutoencoderFeatures(code=5, width=4, epochs=2, batch_size=32, device="cpu").fit(windows.X)
    Z = ae.transform(windows.X[:9])
    assert Z.shape == (9, 5)
    assert len(ae.loss_curve_) == 2
    assert ae.reconstruct(windows.X[:3]).shape == windows.X[:3].shape
    assert list(ae.get_feature_names_out())[-1] == "code04"
    hd.save_model(ae, tmp_path / "ae")
    np.testing.assert_allclose(hd.load_model(tmp_path / "ae").transform(windows.X[:9]), Z, rtol=1e-5, atol=1e-6)
