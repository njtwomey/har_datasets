"""The LightningModule that trains a network to classify windows; subclass it to change how it trains."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import lightning as L
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from har_datasets.core.component import Target
from har_datasets.models.deep.architectures import build_network


class HARClassifierModule(L.LightningModule):
    """Classify windows with any network: cross-entropy, AdamW and a one-cycle learning-rate schedule.

    The network maps ``(batch, channels, time)`` windows to class logits. It is a name in
    :data:`~har_datasets.models.deep.architectures.ARCHITECTURES` (``"fcn"``, ``"resnet"``, ``"deepconvlstm"``), a
    ``torch.nn.Module`` class or a function returning one (or the import path of either), or a built module; see
    :func:`~har_datasets.models.deep.architectures.build_network`.

    Subclass it to change the training and keep the rest: override :meth:`loss` (class weights, focal loss, ...) or
    :meth:`configure_optimizers`, add constructor arguments for them, and pass the subclass to
    :class:`~har_datasets.models.deep.TorchClassifier` (``module=``, with ``module_params=`` for the new arguments).

    Args:
        network: The network, as above.
        n_channels: Input channels.
        n_classes: Output classes.
        n_timesteps: Window length in samples (passed to networks that ask for it).
        network_params: More arguments of the network's class or function (``{"width": 64}``).
        lr: Peak learning rate.
        weight_decay: AdamW weight decay.
        label_smoothing: Cross-entropy label smoothing.

    Training and validation log ``train_loss``, ``train_acc``, ``val_loss`` and ``val_acc`` (epoch means).
    """

    def __init__(
        self,
        network: str | Target | nn.Module,
        n_channels: int,
        n_classes: int,
        *,
        n_timesteps: int | None = None,
        network_params: Mapping[str, Any] | None = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["network"])
        self.net: nn.Module = build_network(
            network, n_channels=n_channels, n_classes=n_classes, n_timesteps=n_timesteps, **(network_params or {})
        )

    def forward(self, x: Tensor) -> Tensor:
        """Class logits for ``x`` shaped ``(batch, channels, time)``."""
        out: Tensor = self.net(x)
        return out

    def loss(self, logits: Tensor, y: Tensor) -> Tensor:
        """The training loss of a batch: cross-entropy with label smoothing. Override it to train differently."""
        return F.cross_entropy(logits, y, label_smoothing=self.hparams["label_smoothing"])

    def _step(self, batch: tuple[Tensor, Tensor], stage: str) -> Tensor:
        x, y = batch
        logits = self(x)
        loss = self.loss(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log_dict({f"{stage}_loss": loss, f"{stage}_acc": acc}, on_step=False, on_epoch=True, batch_size=len(y))
        return loss

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """One optimisation step."""
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Validation loss and accuracy."""
        return self._step(batch, "val")

    def test_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Test loss and accuracy."""
        return self._step(batch, "test")

    def predict_step(self, batch: tuple[Tensor, Tensor] | Tensor, batch_idx: int) -> Tensor:
        """Class probabilities."""
        x = batch[0] if isinstance(batch, list | tuple) else batch
        return torch.softmax(self(x), dim=1)

    def configure_optimizers(self) -> Any:  # noqa: ANN401 - Lightning's return type is a loose union
        """AdamW with a one-cycle schedule stepped per batch."""
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"])
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.hparams["lr"], total_steps=int(self.trainer.estimated_stepping_batches)
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
