"""A scikit-learn classifier that trains a network with Lightning: the built-in ones, or yours.

Wrapping deep models as scikit-learn estimators means they run through exactly the same evaluation
code (``har_datasets.fit_evaluate``, ``cross_val_score``, the benchmark suite) as feature-based models: the same folds,
reports, model cache and experiment records. Your own network (a ``torch.nn.Module`` class) and your own training
(a ``LightningModule``) plug into it; for full control, use
:class:`~har_datasets.models.deep.data.HARDataModule` with your own module and
:func:`~har_datasets.models.deep.training.fit_module` (or your own ``lightning.Trainer``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import lightning as L
import numpy as np
import torch
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import Tags
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_consistent_length, check_is_fitted, column_or_1d

from har_datasets.core.component import Target, call_with_context, import_target
from har_datasets.core.types import FloatArray
from har_datasets.logging import logger
from har_datasets.models.deep.data import HARDataModule
from har_datasets.models.deep.module import HARClassifierModule
from har_datasets.models.deep.training import default_accelerator, fit_module, quiet_lightning, seeded

#: windows per batch when predicting (bounds the memory of prediction, on the device and off it)
PREDICT_BATCH = 1024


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
    """Train a network on windows with Lightning (early stopping on validation loss, best epoch restored).

    **Your own network.** ``network`` is a name in :data:`~har_datasets.models.deep.architectures.ARCHITECTURES`
    (``"fcn"``, ``"resnet"``, ``"deepconvlstm"``), a ``torch.nn.Module`` class or a function returning one, or the
    import path of either (``"my_project.nets:TinyCNN"``). It is built with ``network_params`` plus whichever of
    ``n_channels``, ``n_classes`` and ``n_timesteps`` it accepts, and maps ``(batch, channels, time)`` windows
    (standardised per channel) to class logits.

    **Your own training.** ``module`` is the ``LightningModule`` class that trains the network, by default
    :class:`~har_datasets.models.deep.HARClassifierModule` (cross-entropy, AdamW, one-cycle schedule). Pass a subclass
    of it, or of ``LightningModule`` (or the import path of one) to change the loss, optimiser or anything else. It is
    built with ``module_params`` plus whichever of ``network``, ``network_params``, ``n_channels``, ``n_classes``,
    ``n_timesteps``, ``lr``, ``weight_decay`` and ``label_smoothing`` it accepts. Its batches are ``(windows, class
    indices)``; its ``forward`` returns logits; with validation, it logs ``val_loss``.

    **Your own Trainer settings.** ``trainer_params`` go to ``lightning.Trainer`` (``precision``,
    ``gradient_clip_val``, ``accumulate_grad_batches``, ``max_time``, ``callbacks``, ...), through
    :func:`~har_datasets.models.deep.training.fit_module`. Give callbacks as classes (``"callbacks": [MyCallback]``,
    built for each fit) rather than instances to keep the classifier describable, and so its fitted folds cacheable;
    a metric a callback logs is in ``history_``.

    Classes and functions are kept as given and written as their import paths when the classifier is described
    (:class:`~har_datasets.core.component.Component`: the model cache, experiment records), so a network defined at
    the top level of a notebook works. One defined inside a function, or a lambda, cannot be described: the
    classifier still trains, but its fitted folds are not cached.

    Args:
        network: The network, as above.
        network_params: Arguments of the network (``{"width": 64}``).
        module: The LightningModule class, as above (None: ``HARClassifierModule``).
        module_params: More arguments of the module (those of a subclass, such as a loss's).
        epochs: Maximum epochs.
        batch_size: Mini-batch size.
        lr: Peak learning rate.
        weight_decay: AdamW weight decay.
        label_smoothing: Cross-entropy label smoothing.
        val_fraction: Fraction of training data held out for early stopping (0 disables it).
        patience: Epochs without validation improvement before stopping.
        augment: Augment training windows (random scaling and jitter).
        trainer_params: More ``lightning.Trainer`` arguments, as above.
        accelerator: Lightning accelerator; auto-detected if None.
        random_state: Seed for initialisation, shuffling, augmentation and the validation split. Fitting does not
            change the global random state of torch, numpy or ``random``.

    Attributes:
        module_: The trained LightningModule (on the CPU, in eval mode).
        history_: One dict per epoch: ``epoch``, ``train_loss``, ``val_loss``, ... (``pd.DataFrame(history_)``).
        epochs_trained_: Epochs trained.
        best_epoch_: The epoch whose weights the model holds (None without validation).

    Training prints nothing: Lightning's messages are silenced during ``fit`` (use :func:`har_datasets.enable_logging`
    for this library's own progress messages).
    """

    def __init__(
        self,
        network: str | Target = "fcn",
        *,
        network_params: Mapping[str, Any] | None = None,
        module: str | type[L.LightningModule] | None = None,
        module_params: Mapping[str, Any] | None = None,
        epochs: int = 40,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        label_smoothing: float = 0.1,
        val_fraction: float = 0.15,
        patience: int = 8,
        augment: bool = True,
        trainer_params: Mapping[str, Any] | None = None,
        accelerator: str | None = None,
        random_state: int = 0,
    ) -> None:
        self.network = network
        self.network_params = network_params
        self.module = module
        self.module_params = module_params
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.val_fraction = val_fraction
        self.patience = patience
        self.augment = augment
        self.trainer_params = trainer_params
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
            TypeError: If ``module`` does not build a ``LightningModule``.
        """
        Xa = check_windows_shape(X, type(self).__name__)
        ya = column_or_1d(y, warn=True)
        check_classification_targets(ya)
        check_consistent_length(Xa, ya)
        self.classes_, codes = np.unique(ya, return_inverse=True)
        self.n_features_in_ = int(Xa.shape[1])
        self.n_timesteps_ = int(Xa.shape[2])
        with seeded(self.random_state), quiet_lightning():
            self._train(Xa, codes, groups)
        return self

    def _build_module(self, n_channels: int) -> L.LightningModule:
        """The LightningModule, built with the arguments it accepts."""
        target = self.module if self.module is not None else HARClassifierModule
        cls = import_target(target) if isinstance(target, str) else target
        context = {
            "network": self.network, "network_params": dict(self.network_params or {}), "n_channels": n_channels,
            "n_classes": len(self.classes_), "n_timesteps": self.n_timesteps_, "lr": self.lr,
            "weight_decay": self.weight_decay, "label_smoothing": self.label_smoothing,
        }  # fmt: skip
        module = call_with_context(cls, dict(self.module_params or {}), context)
        if not isinstance(module, L.LightningModule):
            raise TypeError(f"module built a {type(module).__name__}, not a lightning.LightningModule")
        return module

    def _train(self, X: np.ndarray, codes: np.ndarray, groups: ArrayLike | None) -> None:
        data = HARDataModule(
            X, codes.astype(str), subjects=groups, classes=[str(i) for i in range(len(self.classes_))],
            val_fraction=self.val_fraction, batch_size=self.batch_size, augment=self.augment, seed=self.random_state,
        )  # fmt: skip
        self.standardiser_ = data.standardiser
        self.module_ = self._build_module(data.n_channels)
        self.accelerator_ = self.accelerator or default_accelerator()
        logger.info(
            "Training {} on {} | train={} val={} classes={}",
            type(self.module_.net).__name__ if hasattr(self.module_, "net") else type(self.module_).__name__,
            self.accelerator_, len(data.train_idx), len(data.val_idx), len(self.classes_),
        )  # fmt: skip
        fitted = fit_module(
            self.module_, data, epochs=self.epochs, accelerator=self.accelerator_, validate=len(data.val_idx) > 0,
            patience=self.patience, trainer_params=self.trainer_params,
        )  # fmt: skip
        if fitted.best_epoch is not None:
            logger.info("Restored best epoch {} (val_loss={:.4f})", fitted.best_epoch, fitted.best_score)
        self.history_ = fitted.history
        self.epochs_trained_ = fitted.epochs
        self.best_epoch_ = fitted.best_epoch
        self.module_.cpu().eval()  # fitted models are pickled (model cache, worker processes): keep them off the device

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Class probabilities (the softmax of the module's logits), columns ordered as ``classes_``.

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
                    out.append(torch.softmax(module(batch).float(), dim=1).cpu().numpy())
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
