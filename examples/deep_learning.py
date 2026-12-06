"""Deep models: through the sklearn adapter, or with Lightning directly.

Run with ``uv run python examples/deep_learning.py`` (needs the ``torch`` extra).
"""

from __future__ import annotations

import lightning as L
from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

import har_datasets as hd
from har_datasets.evaluation import holdout
from har_datasets.flows import get_flow
from har_datasets.models.deep import HARClassifierModule, HARDataModule, TorchClassifier


class DeepLearningExample(BaseSettings):
    """Train with the sklearn adapter, then with an explicit Lightning Trainer."""

    model_config = SettingsConfigDict(cli_kebab_case=True)

    dataset: str = Field("usc_had", description="Dataset name")
    arch: str = Field("fcn", description="fcn | resnet | deepconvlstm")
    epochs: int = Field(15, description="Training epochs")

    def cli_cmd(self) -> None:
        """Run the example."""
        hd.enable_logging("DEBUG")
        w = get_flow("standard")(hd.load(self.dataset))

        # 1. As a scikit-learn estimator: the same evaluation code as every other model.
        model = TorchClassifier(arch=self.arch, epochs=self.epochs)
        print(hd.fit_evaluate(w, model, strategy="holdout").summary().round(3).to_string())

        # 2. Lightning directly: a DataModule (subject-wise validation) + LightningModule + Trainer.
        train_idx, test_idx = holdout(w)[0]
        data = HARDataModule.from_windows(w, train_idx=train_idx, test_idx=test_idx, batch_size=128)
        module = HARClassifierModule(self.arch, n_channels=data.n_channels, n_classes=len(data.classes))
        trainer = L.Trainer(max_epochs=self.epochs, logger=False, enable_checkpointing=False)
        trainer.fit(module, datamodule=data)
        print(trainer.test(module, datamodule=data))


if __name__ == "__main__":
    CliApp.run(DeepLearningExample)
