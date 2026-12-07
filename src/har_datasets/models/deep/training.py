"""The Lightning training every network in this package goes through, for your modules too.

:func:`fit_module` trains any ``LightningModule`` the way the library's estimators do: quietly (no banners, progress
bars, loggers or checkpoint files), reproducibly from a seed, with early stopping on the validation loss and the
best epoch's weights restored, and returns what happened epoch by epoch.
:class:`~har_datasets.models.deep.TorchClassifier` and
:class:`~har_datasets.features.ConvAutoencoderFeatures` both train through it; call it yourself to train a module of
your own the same way (with a :class:`~har_datasets.models.deep.HARDataModule`, say).

Example::

    data = HARDataModule.from_windows(windows, train_idx=train, test_idx=test)
    module = HARClassifierModule(MyNetwork, n_channels=data.n_channels, n_classes=len(data.classes))
    fitted = fit_module(module, data, epochs=30, patience=5, seed=0, trainer_params={"gradient_clip_val": 1.0})
    pd.DataFrame(fitted.history)  # train_loss, val_loss, val_acc, ... per epoch
"""

from __future__ import annotations

import logging
import math
import random
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping
from torch.utils.data import DataLoader

#: Lightning's loggers, lowered to warnings while a model trains (the library is silent by default)
_LIGHTNING_LOGGERS = ("lightning", "lightning.pytorch", "lightning.fabric", "pytorch_lightning", "lightning_fabric")


def default_accelerator() -> str:
    """Return ``"cuda"``, ``"mps"`` or ``"cpu"``, whichever is available first."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch, numpy and ``random`` for the duration, then give the caller's random states back.

    Training is reproducible from ``seed``, and draws the caller makes afterwards are unaffected by it.
    """
    np_state, py_state = np.random.get_state(), random.getstate()  # noqa: NPY002 - saved to be given back
    cuda = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(seed)
        np.random.seed(seed)  # noqa: NPY002 - reseeds the global state only inside this block
        random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(np_state)  # noqa: NPY002
            random.setstate(py_state)
            if mps is not None:
                torch.mps.set_rng_state(mps)


@contextmanager
def quiet_lightning() -> Iterator[None]:
    """Silence Lightning's info messages and warnings (device summaries, tips, progress notes) for the duration."""
    loggers = [logging.getLogger(name) for name in _LIGHTNING_LOGGERS]
    levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module=r"lightning(_fabric)?(\.|$)")
            warnings.filterwarnings("ignore", module=r"pytorch_lightning(\.|$)")
            warnings.filterwarnings("ignore", message=".*does not have many workers.*")
            yield
    finally:
        for lg, level in zip(loggers, levels, strict=True):
            lg.setLevel(level)


class History(L.Callback):
    """Every epoch's metrics as the module logged them (``train_loss``, ``val_loss``, ...): one dict per epoch.

    Metrics logged per step only are the last step's value; log them with ``on_epoch=True`` for the epoch's mean.
    """

    def __init__(self) -> None:
        self.epochs: list[dict[str, float]] = []

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Record the epoch (Lightning has run its validation by now)."""
        metrics = {k: float(v) for k, v in trainer.callback_metrics.items() if v.numel() == 1}
        self.epochs.append({"epoch": float(trainer.current_epoch), **metrics})


class BestWeights(L.Callback):
    """Keep a copy (on the CPU) of the weights of the epoch with the lowest ``monitor``, and restore them at the end.

    Args:
        monitor: The logged metric to minimise.
    """

    def __init__(self, monitor: str = "val_loss") -> None:
        self.monitor = monitor
        self.score = math.inf
        self.epoch: int | None = None
        self.state: dict[str, torch.Tensor] | None = None

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Copy the weights if this epoch is the best so far."""
        value = trainer.callback_metrics.get(self.monitor)
        if trainer.sanity_checking or value is None or not float(value) < self.score:
            return
        self.score, self.epoch = float(value), trainer.current_epoch
        self.state = {k: v.detach().to("cpu", copy=True) for k, v in pl_module.state_dict().items()}

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Put the best epoch's weights back."""
        if self.state is not None:
            pl_module.load_state_dict(self.state)


@dataclass(frozen=True)
class Fitted:
    """What :func:`fit_module` did.

    Attributes:
        history: One dict per epoch: ``epoch`` and every metric the module logged (``train_loss``, ``val_loss``, ...).
        epochs: Epochs trained (fewer than asked when early stopping ended training).
        best_epoch: The epoch whose weights the module holds (the lowest validation loss); None without validation.
        best_score: Its validation loss; None without validation.
    """

    history: list[dict[str, float]] = field(default_factory=list)
    epochs: int = 0
    best_epoch: int | None = None
    best_score: float | None = None


def fit_module(
    module: L.LightningModule,
    data: L.LightningDataModule | DataLoader[Any],
    *,
    epochs: int,
    accelerator: str | None = None,
    validate: bool = True,
    monitor: str = "val_loss",
    patience: int | None = None,
    trainer_params: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> Fitted:
    """Train ``module`` with Lightning, quietly, and return its history.

    Args:
        module: Any ``LightningModule``. When validating, its validation must log ``monitor``.
        data: A ``LightningDataModule``, or a ``DataLoader`` of training batches (then nothing is validated).
        epochs: Maximum epochs.
        accelerator: Lightning accelerator (``"cpu"``, ``"mps"``, ``"cuda"``, ...); :func:`default_accelerator` if None.
        validate: Run the data module's validation every epoch, keep the weights of the epoch with the lowest
            ``monitor`` and restore them at the end.
        monitor: The validation metric to minimise.
        patience: Stop after this many epochs without improvement of ``monitor`` (None: never stop early).
        trainer_params: More arguments of ``lightning.Trainer`` (``precision``, ``gradient_clip_val``,
            ``accumulate_grad_batches``, ``max_time``, ``callbacks``, ...). They win over the defaults here. Their
            ``callbacks`` are callback instances or classes (built with no arguments for each fit); they run before
            the ones here, so what they log at the end of an epoch is in its history.
        seed: Seed torch, numpy and ``random`` for training, and give the caller's random states back after it (see
            :func:`seeded`); None leaves the random states alone.

    Returns:
        The history, epochs trained and best epoch. The module holds the best epoch's weights, on the device it was
        trained on.
    """
    validate = validate and not isinstance(data, DataLoader)
    history, best = History(), BestWeights(monitor)
    params = dict(trainer_params or {})
    given = params.pop("callbacks", None) or []
    callbacks: list[L.Callback] = [c() if isinstance(c, type) else c for c in given]  # before the history records
    callbacks.append(history)
    if validate:
        callbacks.append(best)
        if patience is not None:
            callbacks.append(EarlyStopping(monitor=monitor, patience=patience, mode="min"))
    defaults: dict[str, Any] = {
        "max_epochs": epochs,
        "accelerator": accelerator or default_accelerator(),
        "devices": 1,
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "num_sanity_val_steps": 0,
        "limit_val_batches": 1.0 if validate else 0,
    }
    with seeded(seed) if seed is not None else nullcontext(), quiet_lightning():
        trainer = L.Trainer(**{**defaults, **params}, callbacks=callbacks)
        if isinstance(data, DataLoader):
            trainer.fit(module, train_dataloaders=data)
        else:
            trainer.fit(module, datamodule=data)
    return Fitted(
        history=history.epochs,
        epochs=trainer.current_epoch,
        best_epoch=best.epoch if validate else None,
        best_score=best.score if validate and best.epoch is not None else None,
    )


__all__ = ["BestWeights", "Fitted", "History", "default_accelerator", "fit_module", "quiet_lightning", "seeded"]
