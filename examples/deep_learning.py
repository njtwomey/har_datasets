"""Deep models: through the sklearn adapter (a built-in network, or your own), or with Lightning directly.

Run with ``uv run python examples/deep_learning.py`` (needs the ``torch`` extra).
"""

from __future__ import annotations

import torch
from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from torch import nn

import har_datasets as hd
from har_datasets.evaluation import holdout
from har_datasets.flows import get_flow
from har_datasets.models.deep import HARClassifierModule, HARDataModule, TorchClassifier, fit_module


class TinyCNN(nn.Module):
    """Your own network: any module mapping (batch, channels, time) windows to class logits."""

    def __init__(self, n_channels: int, n_classes: int, width: int = 32) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(n_channels, width, 9, padding=4), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits."""
        out: torch.Tensor = self.head(self.body(x).flatten(1))
        return out


class DeepLearningExample(BaseSettings):
    """Train with the sklearn adapter, then with an explicit Lightning Trainer."""

    model_config = SettingsConfigDict(cli_kebab_case=True)

    dataset: str = Field("usc_had", description="Dataset name")
    network: str = Field("fcn", description="fcn | resnet | deepconvlstm | tiny (the TinyCNN above)")
    epochs: int = Field(15, description="Training epochs")

    def cli_cmd(self) -> None:
        """Run the example."""
        hd.enable_logging("DEBUG")
        w = get_flow("standard")(hd.load(self.dataset))

        network = TinyCNN if self.network == "tiny" else self.network

        # 1. As a scikit-learn estimator: the same evaluation code as every other model.
        model = TorchClassifier(network, epochs=self.epochs)
        print(hd.fit_evaluate(w, model, strategy="holdout").summary().round(3).to_string())

        # 2. Lightning directly: a DataModule (subject-wise validation) + LightningModule, trained by fit_module.
        train_idx, test_idx = holdout(w)[0]
        data = HARDataModule.from_windows(w, train_idx=train_idx, test_idx=test_idx, batch_size=128)
        module = HARClassifierModule(network, n_channels=data.n_channels, n_classes=len(data.classes))
        fitted = fit_module(module, data, epochs=self.epochs, patience=5, seed=0)
        print(f"best epoch {fitted.best_epoch} of {fitted.epochs}: val_loss {fitted.best_score:.3f}")


if __name__ == "__main__":
    CliApp.run(DeepLearningExample)
