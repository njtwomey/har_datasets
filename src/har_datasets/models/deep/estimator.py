"""A scikit-learn classifier that trains a Lightning module.

Wrapping deep models as scikit-learn estimators means they run through exactly the same evaluation
code (``har_datasets.fit_evaluate``, ``cross_val_score``, the benchmark suite) as feature-based models. For full
control use :class:`~har_datasets.models.deep.data.HARDataModule` and
:class:`~har_datasets.models.deep.module.HARClassifierModule` with your own ``lightning.Trainer``.
"""

from __future__ import annotations

import tempfile
import warnings
from typing import Self

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import Tags
from torch.utils.data import DataLoader

from har_datasets.core.types import FloatArray, StrArray
from har_datasets.logging import logger
from har_datasets.models.deep.data import HARDataModule, Standardiser, WindowDataset
from har_datasets.models.deep.module import HARClassifierModule


def default_accelerator() -> str:
    """Return ``"cuda"``, ``"mps"`` or ``"cpu"``, whichever is available first."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
        random_state: Seed for initialisation, shuffling and the validation split.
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
            y: Labels.
            groups: Optional subject ids; if given, validation data is held out by subject.

        Returns:
            The fitted classifier.
        """
        L.seed_everything(self.random_state, workers=True, verbose=False)
        data = HARDataModule(
            X, y, subjects=groups, val_fraction=self.val_fraction, batch_size=self.batch_size, augment=self.augment,
            seed=self.random_state,
        )  # fmt: skip
        self.classes_: StrArray = np.asarray(data.classes)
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
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*does not have many workers.*")
                trainer.fit(self.module_, datamodule=data)
            if checkpoint is not None and checkpoint.best_model_path:
                state = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)["state_dict"]
                self.module_.load_state_dict(state)
                logger.info("Restored best epoch (val_loss={:.4f})", float(checkpoint.best_model_score or 0.0))
        self.epochs_trained_ = trainer.current_epoch
        self.module_.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Class probabilities, columns ordered as ``classes_``."""
        self.module_.eval()
        device = next(self.module_.parameters()).device
        data = WindowDataset(self.standardiser_(X), np.zeros(len(np.asarray(X)), dtype=np.intp))
        out = [self.module_.predict_step(xb.to(device), 0).cpu().numpy() for xb, _ in DataLoader(data, batch_size=1024)]
        proba = np.concatenate(out).astype(np.float64)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> StrArray:
        """Most probable class per window."""
        result: StrArray = self.classes_[self.predict_proba(X).argmax(axis=1)]
        return result


__all__ = ["Standardiser", "TorchClassifier", "default_accelerator"]
