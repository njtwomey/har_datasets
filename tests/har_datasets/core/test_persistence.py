from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from har_datasets.core.persistence import load_model, read_manifest, save_model


class Native:
    def __init__(self, value: int) -> None:
        self.value = value

    def save(self, directory: Path) -> None:
        (directory / "native.json").write_text(json.dumps({"value": self.value}))

    @classmethod
    def load(cls, directory: Path) -> Native:
        return cls(json.loads((directory / "native.json").read_text())["value"])


def test_joblib_round_trip(tmp_path):
    X = np.random.default_rng(0).normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    path = save_model(model, tmp_path / "m", meta={"fold": 0})
    manifest = read_manifest(path)
    assert manifest["format"] == "joblib" and manifest["meta"] == {"fold": 0}
    assert "scikit-learn" in manifest["versions"]
    np.testing.assert_array_equal(load_model(path).predict(X), model.predict(X))
    save_model(model, path)  # overwriting is fine
    assert not (tmp_path / "m.tmp").exists()


def test_native_protocol(tmp_path, monkeypatch):
    from har_datasets.core import persistence

    path = save_model(Native(7), tmp_path / "n")
    manifest = read_manifest(path)
    assert manifest["format"] == "native" and (path / "native.json").exists()
    # the class is imported back from its path in the manifest, so it must be importable there
    monkeypatch.setattr(persistence, "import_target", lambda target: Native)
    loaded = load_model(path)
    assert isinstance(loaded, Native) and loaded.value == 7


def test_loading_warns_about_other_library_versions(tmp_path):
    import pytest

    model = LogisticRegression().fit(np.eye(4), [0, 1, 0, 1])
    path = save_model(model, tmp_path / "m")
    manifest = read_manifest(path)
    manifest["versions"] = {**manifest["versions"], "scikit-learn": "0.1", "har-datasets": "0.0.1"}
    (path / "model.json").write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match=r"har-datasets 0\.0\.1 \(now .*scikit-learn 0\.1"):
        load_model(path)
