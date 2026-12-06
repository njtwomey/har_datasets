from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest


def test_autoencoder_features_roundtrip(windows, tmp_path):
    pytest.importorskip("torch")
    import har_datasets as hd
    from har_datasets.features import ConvAutoencoderFeatures

    ae = ConvAutoencoderFeatures(code=5, width=4, epochs=2, batch_size=32, device="cpu").fit(windows.X[::4])
    Z = ae.transform(windows.X[:9])
    assert Z.shape == (9, 5)
    assert len(ae.loss_curve_) == 2
    assert ae.reconstruct(windows.X[:3]).shape == windows.X[:3].shape
    assert list(ae.get_feature_names_out())[-1] == "code04"
    hd.save_model(ae, tmp_path / "ae")
    np.testing.assert_allclose(hd.load_model(tmp_path / "ae").transform(windows.X[:9]), Z, rtol=1e-5, atol=1e-6)


def test_autoencoder_conventions(windows):
    pytest.importorskip("torch")
    import random

    import torch
    from sklearn.exceptions import NotFittedError

    from har_datasets.features import ConvAutoencoderFeatures

    ae = ConvAutoencoderFeatures(code=3, width=4, epochs=1, batch_size=64, device="cpu")
    with pytest.raises(NotFittedError):
        ae.transform(windows.X[:2])
    state = np.random.get_state  # the global state is what must stay untouched
    before = state()[1].copy(), random.getstate(), torch.random.get_rng_state().clone()
    ae.fit(windows.X[::4])
    assert np.array_equal(before[0], state()[1]) and before[1] == random.getstate()
    assert torch.equal(before[2], torch.random.get_rng_state())
    again = ConvAutoencoderFeatures(code=3, width=4, epochs=1, batch_size=64, device="cpu").fit(windows.X[::4])
    np.testing.assert_allclose(ae.transform(windows.X[:5]), again.transform(windows.X[:5]), rtol=1e-5, atol=1e-6)
    assert ae.n_features_in_ == windows.X.shape[1]
    with pytest.raises(ValueError, match="fitted on"):
        ae.transform(windows.X[:2, :3])


_WITHOUT_TORCH = """
import sys

class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"torch", "lightning"}:
            raise ImportError(f"No module named {name!r}")

sys.meta_path.insert(0, Blocked())
import numpy as np
import har_datasets.features as F

assert "torch" not in sys.modules
ae = F.ConvAutoencoderFeatures(epochs=1)
try:
    ae.fit(np.zeros((4, 3, 32), dtype=np.float32))
except ImportError as error:
    print(error)
"""


def test_autoencoder_imports_torch_only_when_fitted():
    out = subprocess.run([sys.executable, "-c", _WITHOUT_TORCH], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert "'torch' extra" in out.stdout and "har-datasets[torch]" in out.stdout


def test_both_learned_extractors_are_features():
    import har_datasets as hd
    from har_datasets.features.learned import autoencoder, sparse_coding

    assert hd.features.ConvAutoencoderFeatures is autoencoder.ConvAutoencoderFeatures
    assert hd.features.SparseCodingFeatures is sparse_coding.SparseCodingFeatures
    pytest.importorskip("lightning")  # importing models.deep needs the torch extra
    import har_datasets.models.deep as deep

    assert not hasattr(deep, "ConvAutoencoderFeatures")
