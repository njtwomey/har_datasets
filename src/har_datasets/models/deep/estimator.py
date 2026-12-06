"""A scikit-learn classifier that trains a Lightning module.

Wrapping deep models as scikit-learn estimators means they run through exactly the same evaluation
code (``har_datasets.fit_evaluate``, ``cross_val_score``, the benchmark suite) as feature-based models. For full
control use :class:`~har_datasets.models.deep.data.HARDataModule` and
:class:`~har_datasets.models.deep.module.HARClassifierModule` with your own ``lightning.Trainer``.
"""

from __future__ import annotations

import logging
import random
import tempfile
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Self

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import Tags
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_consistent_length, check_is_fitted, column_or_1d

from har_datasets.core.types import FloatArray
from har_datasets.logging import logger
from har_datasets.models.deep.data import HARDataModule
from har_datasets.models.deep.module import HARClassifierModule

#: Lightning's loggers, lowered to warnings while a model trains (the library is silent by default)
_LIGHTNING_LOGGERS = ("lightning", "lightning.pytorch", "lightning.fabric", "pytorch_lightning", "lightning_fabric")


#: windows per batch when predicting (bounds the memory of prediction, on the device and off it)
PREDICT_BATCH = 1024


def default_accelerator() -> str:
    """Return ``"cuda"``, ``"mps"`` or ``"cpu"``, whichever is available first."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def inference_device(accelerator: str) -> torch.device:
    """The device to predict on for a Lightning accelerator name: that device if this machine has it, else the CPU.

    ``"gpu"`` is CUDA or, without it, Apple's MPS; ``"auto"`` is :func:`default_accelerator`. A model trained on a
    GPU and loaded on a machine without one predicts on the CPU.

    Example:
        >>> inference_device("cpu")
        device(type='cpu')
    """
    name = accelerator.lower()
    if name == "auto":
        name = default_accelerator()
    if name in ("cuda", "gpu") and torch.cuda.is_available():
        return torch.device("cuda")
    if name in ("mps", "gpu") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


def check_windows_shape(X: ArrayLike, who: str) -> np.ndarray:
    """``X`` as an array of windows ``(n, channels, time)``.

    Raises:
        ValueError: If ``X`` is not three-dimensional.
    """
    arr = np.asarray(X)
    if arr.ndim != 3:
        raise ValueError(f"{who} needs windows shaped (n, channels, time), got shape {arr.shape}")
    return arr


class TorchClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Train an architecture with Lightning (early stopping on validation loss, best checkpoint restored).

    Args:
        arch: Architecture name (``fcn``, ``resnet``, ``deepconvlstm``).
        epochs: Maximum epochs.
        batch_size: Mini-batch size.
        lr: Peak learning rate.
        weight_decay: AdamW weight decay.
        label_smoothing: Cross-entropy label smoothing.
        val_fraction: Fraction of training data held out for early stopping (0 disables it).
        patience: Epochs without validation improvement before stopping.
        augment: Augment training windows (random scaling and jitter).
        width: Width parameter for the architecture, if it has one.
        accelerator: Lightning accelerator; auto-detected if None.
        random_state: Seed for initialisation, shuffling, augmentation and the validation split. Fitting does not
            change the global random state of torch, numpy or ``random``.

    Training prints nothing: Lightning's messages are silenced during ``fit`` (use :func:`har_datasets.enable_logging`
    for this library's own progress messages).
    """

    def __init__(
        self,
        arch: str = "fcn",
        epochs: int = 40,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        label_smoothing: float = 0.1,
        val_fraction: float = 0.15,
        patience: int = 8,
        augment: bool = True,
        width: int | None = None,
        accelerator: str | None = None,
        random_state: int = 0,
    ) -> None:
        self.arch = arch
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.val_fraction = val_fraction
        self.patience = patience
        self.augment = augment
        self.width = width
        self.accelerator = accelerator
        self.random_state = random_state

    def __sklearn_tags__(self) -> Tags:
        """Declare that 3D input is accepted."""
        tags: Tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        return tags

    def fit(self, X: ArrayLike, y: ArrayLike, groups: ArrayLike | None = None) -> Self:
        """Train on windows.

        Args:
            X: Windows shaped ``(n, channels, time)``.
            y: Labels (any type; ``classes_`` and predictions keep it).
            groups: Optional subject ids; if given (from at least three subjects), validation data for early
                stopping is held out by subject, else by random windows, with a warning.

        Returns:
            The fitted classifier.

        Raises:
            ValueError: For inputs that are not windows, or continuous (regression) targets.
        """
        Xa = check_windows_shape(X, type(self).__name__)
        ya = column_or_1d(y, warn=True)
        check_classification_targets(ya)
        check_consistent_length(Xa, ya)
        self.classes_, codes = np.unique(ya, return_inverse=True)
        self.n_features_in_ = int(Xa.shape[1])
        with seeded(self.random_state), quiet_lightning():
            self._train(Xa, codes, groups)
        return self

    def _train(self, X: np.ndarray, codes: np.ndarray, groups: ArrayLike | None) -> None:
        data = HARDataModule(
            X, codes.astype(str), subjects=groups, classes=[str(i) for i in range(len(self.classes_))],
            val_fraction=self.val_fraction, batch_size=self.batch_size, augment=self.augment, seed=self.random_state,
        )  # fmt: skip
        self.standardiser_ = data.standardiser
        self.module_ = HARClassifierModule(
            self.arch, data.n_channels, len(self.classes_), lr=self.lr, weight_decay=self.weight_decay,
            label_smoothing=self.label_smoothing, width=self.width,
        )  # fmt: skip
        self.accelerator_ = self.accelerator or default_accelerator()
        has_val = len(data.val_idx) > 0
        with tempfile.TemporaryDirectory() as ckpt_dir:
            callbacks: list[L.Callback] = []
            checkpoint = None
            if has_val:
                checkpoint = ModelCheckpoint(dirpath=ckpt_dir, monitor="val_loss", mode="min", save_weights_only=True)
                callbacks += [EarlyStopping(monitor="val_loss", patience=self.patience, mode="min"), checkpoint]
            trainer = L.Trainer(
                max_epochs=self.epochs,
                accelerator=self.accelerator_,
                devices=1,
                callbacks=callbacks,
                logger=False,
                enable_checkpointing=has_val,
                enable_progress_bar=False,
                enable_model_summary=False,
                limit_val_batches=1.0 if has_val else 0,
                num_sanity_val_steps=0,
            )
            logger.info(
                "Training {} on {} | train={} val={} classes={}",
                self.arch, self.accelerator_, len(data.train_idx), len(data.val_idx), len(self.classes_),
            )  # fmt: skip
            trainer.fit(self.module_, datamodule=data)
            if checkpoint is not None and checkpoint.best_model_path:
                state = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)["state_dict"]
                self.module_.load_state_dict(state)
                logger.info("Restored best epoch (val_loss={:.4f})", float(checkpoint.best_model_score or 0.0))
        self.epochs_trained_ = trainer.current_epoch
        self.module_.eval()

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Class probabilities, columns ordered as ``classes_``.

        Runs on the device the model was trained on (the CPU if this machine does not have it, see
        :func:`inference_device`), :data:`PREDICT_BATCH` windows at a time; the model is back on the CPU afterwards.

        Raises:
            sklearn.exceptions.NotFittedError: Before ``fit``.
            ValueError: For inputs that are not windows with the channels seen in ``fit``.
        """
        check_is_fitted(self)
        Xa = check_windows_shape(X, type(self).__name__)
        if Xa.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {Xa.shape[1]} features, but {type(self).__name__} is expecting {self.n_features_in_} "
                "features as input (channels)"
            )
        device = inference_device(getattr(self, "accelerator_", "cpu"))
        module = self.module_.eval()
        out: list[np.ndarray] = []
        try:
            module.to(device)
            with torch.inference_mode():
                for start in range(0, len(Xa), PREDICT_BATCH):
                    batch = torch.from_numpy(self.standardiser_(Xa[start : start + PREDICT_BATCH])).to(device)
                    out.append(module.predict_step(batch, 0).float().cpu().numpy())
        finally:
            module.to("cpu")  # fitted models are pickled (the model cache, worker processes): keep them off the device
        proba = np.concatenate(out).astype(np.float64) if out else np.empty((0, len(self.classes_)))
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Most probable class per window."""
        return self.predict_with_proba(X)[0]

    def predict_with_proba(self, X: ArrayLike) -> tuple[np.ndarray, FloatArray]:
        """``(predict(X), predict_proba(X))`` from one pass of the network."""
        proba = self.predict_proba(X)
        labels: np.ndarray = self.classes_[proba.argmax(axis=1)]
        return labels, proba


__all__ = ["PREDICT_BATCH", "TorchClassifier", "default_accelerator", "inference_device", "quiet_lightning", "seeded"]
