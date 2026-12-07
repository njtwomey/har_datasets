from __future__ import annotations

import random

import numpy as np
import pytest

import har_datasets as hd

torch = pytest.importorskip("torch")
L = pytest.importorskip("lightning")


class LogsRate(L.Callback):
    """A callback given as a class: built for each fit, described by its import path; what it logs is in history_."""

    def on_train_epoch_end(self, trainer, pl_module):
        pl_module.log("lr", trainer.optimizers[0].param_groups[0]["lr"])


def _small(windows):
    """A quarter of the windows, every subject kept: enough to train a few batches quickly."""
    return windows[np.arange(len(windows)) % 4 == 0]


def _model(**kw):
    from har_datasets.models.deep import TorchClassifier

    return TorchClassifier(**{"network": "fcn", "epochs": 2, "batch_size": 32, "network_params": {"width": 8},
                              "accelerator": "cpu", "patience": 5, **kw})  # fmt: skip


SMALL = {"fcn": {"width": 8}, "resnet": {"width": 8}, "deepconvlstm": {"filters": 8, "hidden": 16}}


@pytest.mark.parametrize("network", ["fcn", "resnet", "deepconvlstm"])
def test_torch_models(windows, network):
    w = _small(windows)
    est = _model(network=network, network_params=SMALL[network]).fit(w.X, w.y, groups=w.subjects)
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
    est = _model(epochs=6, network_params={"width": 16}, val_fraction=0.0).fit(windows.X[~test], windows.y[~test])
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
    forward = est.module_.forward
    monkeypatch.setattr(est.module_, "forward", lambda batch: (seen.append(batch.device.type), forward(batch))[1])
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


class TinyNet(torch.nn.Module):
    """Your own network: told its input's shape by name, with an argument of its own."""

    def __init__(self, n_channels: int, n_classes: int, n_timesteps: int, hidden: int = 4) -> None:
        super().__init__()
        self.shape = (n_channels, n_timesteps)
        self.layers = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(n_channels * n_timesteps, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_classes),
        )  # fmt: skip

    def forward(self, x):
        return self.layers(x)


def tiny_net(n_channels: int, n_classes: int) -> torch.nn.Module:
    """A network from a function."""
    return torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(), torch.nn.Linear(n_channels, n_classes)
    )


def _counting_module():
    from har_datasets.models.deep import HARClassifierModule

    class Counting(HARClassifierModule):
        pass

    return Counting


from har_datasets.models.deep.module import HARClassifierModule as _Base  # noqa: E402


class Weighted(_Base):
    """Your own training: a subclass with an argument of its own and another loss."""

    def __init__(self, *args, weight: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.weight = weight
        self.calls = 0

    def loss(self, logits, y):
        self.calls += 1
        return self.weight * torch.nn.functional.cross_entropy(logits, y)


def test_your_own_network_by_class_function_or_path(windows):
    w = _small(windows)
    by_class = _model(network=TinyNet, network_params={"hidden": 6}).fit(w.X, w.y, groups=w.subjects)
    assert isinstance(by_class.module_.net, TinyNet) and by_class.module_.net.shape == w.X.shape[1:]
    assert by_class.module_.net.layers[1].out_features == 6
    by_path = _model(network=f"{__name__}:TinyNet", network_params={"hidden": 6}).fit(w.X, w.y, groups=w.subjects)
    np.testing.assert_allclose(by_class.predict_proba(w.X[:8]), by_path.predict_proba(w.X[:8]), rtol=1e-5, atol=1e-6)
    by_function = _model(network=tiny_net, network_params=None).fit(w.X, w.y, groups=w.subjects)
    assert by_function.predict_proba(w.X[:3]).shape == (3, 3)
    with pytest.raises(KeyError, match="Unknown network 'tinynet'"):
        _model(network="tinynet").fit(w.X, w.y, groups=w.subjects)


def test_history_and_best_epoch(windows):
    w = _small(windows)
    est = _model(epochs=3, patience=10).fit(w.X, w.y, groups=w.subjects)
    assert [h["epoch"] for h in est.history_] == [0.0, 1.0, 2.0]
    assert {"train_loss", "train_acc", "val_loss", "val_acc"} <= set(est.history_[0])
    losses = [h["val_loss"] for h in est.history_]
    assert est.best_epoch_ == int(np.argmin(losses)) and est.epochs_trained_ == 3
    no_val = _model(epochs=2, val_fraction=0.0).fit(w.X, w.y)
    assert no_val.best_epoch_ is None and "val_loss" not in no_val.history_[0]


def test_your_own_module_and_trainer_settings(windows):
    import lightning as L

    class Count(L.Callback):
        epochs = 0

        def on_train_epoch_end(self, trainer, pl_module):
            Count.epochs += 1

    w = _small(windows)
    est = _model(module=Weighted, module_params={"weight": 0.5}, trainer_params={"callbacks": [Count()],
                 "gradient_clip_val": 1.0}).fit(w.X, w.y, groups=w.subjects)  # fmt: skip
    assert isinstance(est.module_, Weighted) and est.module_.weight == 0.5 and est.module_.calls > 0
    assert Count.epochs == est.epochs_trained_ == 2

    from har_datasets.core.component import Component

    by_class = _model(trainer_params={"callbacks": [LogsRate]})
    assert f'"callbacks":[{{"ref":"{__name__}.LogsRate"}}]' in Component.from_object(by_class).model_dump_json()
    rates = [h["lr"] for h in by_class.fit(w.X, w.y, groups=w.subjects).history_]
    assert len(rates) == 2 and rates[0] != rates[1]  # the one-cycle schedule, as the callback logged it
    with pytest.raises(TypeError, match=r"not a lightning\.LightningModule"):
        _model(module=tiny_net).fit(w.X, w.y, groups=w.subjects)


def test_your_own_network_is_described_by_its_import_path(windows):
    from har_datasets.core.component import Component
    from har_datasets.models.deep import TorchClassifier

    spec = Component.from_object(TorchClassifier(TinyNet, network_params={"hidden": 6}, module=Weighted))
    text = spec.model_dump_json()
    assert f'"network":{{"ref":"{__name__}.TinyNet"}}' in text and f'{{"ref":"{__name__}.Weighted"}}' in text
    rebuilt = Component.model_validate_json(text).build()
    assert rebuilt.network is TinyNet and rebuilt.module is Weighted and rebuilt.network_params == {"hidden": 6}
    with pytest.raises(TypeError, match="inside a function"):
        Component.from_object(TorchClassifier(module=_counting_module()))


def test_fit_module_trains_any_lightning_module(windows):
    from har_datasets.models.deep import HARClassifierModule, HARDataModule, fit_module

    w = _small(windows)
    data = HARDataModule.from_windows(w, batch_size=32)
    module = HARClassifierModule(TinyNet, n_channels=w.X.shape[1], n_classes=3, n_timesteps=w.X.shape[2])
    fitted = fit_module(module, data, epochs=2, accelerator="cpu", seed=0)
    assert fitted.epochs == 2 and len(fitted.history) == 2 and fitted.best_epoch in (0, 1)
    assert fitted.best_score == min(h["val_loss"] for h in fitted.history)
