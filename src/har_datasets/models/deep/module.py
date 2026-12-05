"""Lightning module wrapping any classification architecture."""

from __future__ import annotations

from typing import Any

import lightning as L
import torch
from torch import Tensor, nn

from har_datasets.models.deep.architectures import ARCHITECTURES


class HARClassifierModule(L.LightningModule):
    """Cross-entropy classification with AdamW and a one-cycle learning-rate schedule.

    Args:
        arch: Name in :data:`~har_datasets.models.deep.architectures.ARCHITECTURES`.
        n_channels: Input channels.
        n_classes: Output classes.
        lr: Peak learning rate.
        weight_decay: AdamW weight decay.
        label_smoothing: Cross-entropy label smoothing.
        width: Optional width passed to the architecture.
    """

    def __init__(
        self,
        arch: str,
        n_channels: int,
        n_classes: int,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        label_smoothing: float = 0.1,
        width: int | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        try:
            cls = ARCHITECTURES[arch]
        except KeyError:
            raise KeyError(f"Unknown architecture {arch!r}; available: {sorted(ARCHITECTURES)}") from None
        kwargs = {"width": width} if width is not None and arch != "deepconvlstm" else {}
        self.net: nn.Module = cls(n_channels, n_classes, **kwargs)
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, x: Tensor) -> Tensor:
        """Class logits for ``x`` shaped ``(batch, channels, time)``."""
        out: Tensor = self.net(x)
        return out

    def _step(self, batch: tuple[Tensor, Tensor], stage: str) -> Tensor:
        x, y = batch
        logits = self(x)
        loss: Tensor = self.loss_fn(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log_dict({f"{stage}_loss": loss, f"{stage}_acc": acc}, prog_bar=stage != "train", batch_size=len(y))
        return loss

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """One optimisation step."""
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Validation loss / accuracy."""
        return self._step(batch, "val")

    def test_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Test loss / accuracy."""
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
