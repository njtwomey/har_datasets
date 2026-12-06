from __future__ import annotations

import random

import numpy as np
import pytest

import har_datasets as hd

torch = pytest.importorskip("torch")


def _small(windows):
    """A quarter of the windows, every subject kept: enough to train a few batches quickly."""
    return windows[np.arange(len(windows)) % 4 == 0]


def _model(**kw):
    from har_datasets.models.deep import TorchClassifier

    return TorchClassifier(**{"arch": "fcn", "epochs": 2, "batch_size": 32, "width": 8, "accelerator": "cpu",
                              "patience": 5, **kw})  # fmt: skip


@pytest.mark.parametrize("arch", ["fcn", "resnet", "deepconvlstm"])
def test_torch_models(windows, arch):
    w = _small(windows)
    est = _model(arch=arch).fit(w.X, w.y, groups=w.subjects)
    proba = est.predict_proba(w.X[:10])
    assert proba.shape == (10, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-5)
    assert set(est.predict(w.X)) <= set(w.y)
    assert est.epochs_trained_ >= 1


def _random_state():
    numpy_state = np.random.get_state()  # noqa: NPY002 - the global state is what must stay untouched
    return numpy_state[1].copy(), random.getstate(), torch.random.get_rng_state().clone()


def test_training_is_reproducible_quiet_and_leaves_global_random_state_alone(windows, capfd):
    w = _small(windows)
    np.random.seed(1)  # noqa: NPY002 - the global state is what must stay untouched
    random.seed(1)
    torch.manual_seed(1)
    before = _random_state()
    a = _model().fit(w.X, w.y, groups=w.subjects)
    after = _random_state()
    assert np.array_equal(before[0], after[0]) and before[1] == after[1] and torch.equal(before[2], after[2])
    b = _model().fit(w.X, w.y, groups=w.subjects)
    np.testing.assert_allclose(a.predict_proba(w.X), b.predict_proba(w.X), rtol=1e-5, atol=1e-6)
    out, err = capfd.readouterr()
    assert out == "" and err == ""  # no Lightning banners, tips or progress bars


def test_sklearn_conventions(windows):
    from sklearn.exceptions import NotFittedError

    w = _small(windows)
    with pytest.raises(NotFittedError):
        _model().predict(w.X)
    codes = np.unique(w.y, return_inverse=True)[1] + 1  # integer labels stay integers
    est = _model(epochs=1).fit(w.X, codes, groups=w.subjects)
    assert est.classes_.tolist() == [1, 2, 3] and est.predict(w.X[:5]).dtype.kind == "i"
    assert est.n_features_in_ == w.X.shape[1]
    with pytest.raises(ValueError, match="expecting"):
        est.predict(w.X[:, :3])
    with pytest.raises(ValueError, match=r"\(n, channels, time\)"):
        est.predict(w.X[:, 0])
    with pytest.raises(ValueError, match="Unknown label type"):
        _model().fit(w.X, np.linspace(0, 1, len(w)))


def test_learns_subjects_it_has_not_seen(windows):
    """Trained on three subjects, it labels the fourth's windows well above chance (a third, for three classes)."""
    test = windows.subjects == "3"
    est = _model(epochs=6, width=16, val_fraction=0.0).fit(windows.X[~test], windows.y[~test])
    assert (est.predict(windows.X[test]) == windows.y[test]).mean() > 0.8


def test_predict_with_proba_is_one_pass_of_the_network(windows, monkeypatch):
    from har_datasets.models.routing import predictions

    w = _small(windows)
    est = _model(epochs=1).fit(w.X, w.y, groups=w.subjects)
    labels, proba = est.predict_with_proba(w.X)
    assert (labels == est.predict(w.X)).all() and (labels == est.classes_[proba.argmax(1)]).all()
    np.testing.assert_array_equal(proba, est.predict_proba(w.X))
    calls = []
    original = est.predict_proba
    monkeypatch.setattr(est, "predict_proba", lambda X: (calls.append(len(X)), original(X))[1])
    routed = predictions(est, w.X)  # what fit_evaluate calls
    assert calls == [len(w)] and (routed.labels == labels).all() and np.array_equal(routed.proba, proba)


def test_predicts_in_batches_and_stays_on_the_cpu(windows, monkeypatch):
    from har_datasets.models.deep import estimator

    w = _small(windows)
    est = _model(epochs=1).fit(w.X, w.y, groups=w.subjects)
    whole = est.predict_proba(w.X)
    monkeypatch.setattr(estimator, "PREDICT_BATCH", 7)
    np.testing.assert_allclose(est.predict_proba(w.X), whole, rtol=1e-6, atol=1e-7)
    assert est.predict_proba(w.X[:0]).shape == (0, 3)
    assert {p.device.type for p in est.module_.parameters()} == {"cpu"}


def test_inference_device(monkeypatch):
    from har_datasets.models.deep.estimator import inference_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert {inference_device(name).type for name in ["cpu", "cuda", "gpu", "mps", "auto", "tpu"]} == {"cpu"}
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert [inference_device(name).type for name in ["gpu", "MPS", "auto", "cuda"]] == ["mps", "mps", "mps", "cpu"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert [inference_device(name).type for name in ["gpu", "cuda", "auto", "cpu"]] == ["cuda", "cuda", "cuda", "cpu"]


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU (CUDA or MPS)"
)
def test_predicts_on_the_accelerator_it_trained_on(windows, monkeypatch):
    from har_datasets.models.deep import default_accelerator

    w = _small(windows)
    accelerator = default_accelerator()
    est = _model(epochs=1, accelerator=accelerator).fit(w.X, w.y, groups=w.subjects)
    seen = []
    step = est.module_.predict_step
    monkeypatch.setattr(
        est.module_, "predict_step", lambda batch, i: (seen.append(batch.device.type), step(batch, i))[1]
    )
    on_device = est.predict_proba(w.X)
    assert set(seen) == {accelerator}
    assert {p.device.type for p in est.module_.parameters()} == {"cpu"}  # moved back: picklable anywhere
    est.accelerator_ = "cpu"
    seen.clear()
    np.testing.assert_allclose(est.predict_proba(w.X), on_device, atol=1e-4)  # float32 on either device
    assert set(seen) == {"cpu"}


def test_validating_on_random_windows_warns(windows):
    w = _small(windows)
    with pytest.warns(UserWarning, match="random windows"):
        _model(epochs=1).fit(w.X, w.y)  # no subjects: early stopping can only hold out random windows


@pytest.mark.slow
def test_torch_learns(windows):
    from har_datasets.models import BASELINES, build_model

    spec = BASELINES["fcn"].model_copy(
        update={"params": {**BASELINES["fcn"].params, "epochs": 10, "accelerator": "cpu"}}
    )
    res = hd.fit_evaluate(windows, build_model(spec), strategy="kfold-2")
    assert res.summary().loc["accuracy", "mean"] > 0.8
