"""Bring your own scikit-learn model, tune it, and keep every result.

Run with ``uv run python -m demo.tuning --dataset uci_har``. Writes ``results.json`` (every metric: per fold,
pooled, across folds, per class, contingency tables, calibration) and ``predictions.parquet`` to ``--out``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.core.cache import Cache
from har_datasets.core.config import results_dir
from har_datasets.flows import get_flow


class TuningDemo(BaseSettings):
    """Nested, subject-wise grid search of an SGD classifier on hand-crafted features."""

    model_config = SettingsConfigDict(cli_parse_args=True, cli_kebab_case=True)

    dataset: str = Field("uci_har", description="Dataset name")
    strategy: str = Field("kfold-3", description="Evaluation strategy (loso, kfold-<k>, predefined, holdout)")
    out: Path = Field(default_factory=lambda: results_dir("examples", "uci_har_sgd"), description="Output directory")

    def cli_cmd(self) -> None:
        """Run the demo."""
        hd.enable_logging("INFO")
        cache = Cache()
        windows = get_flow("standard")(hd.load(self.dataset), cache=cache)
        result = hd.fit_evaluate(
            windows,
            model=make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)),
            features="hand_crafted",
            strategy=self.strategy,
            grid_search={"sgdclassifier__alpha": [1e-4, 1e-3]},
            inner_splits=2,
            cache=cache,
        )
        result.save(self.out)
        summary = result.summary()
        print(summary.loc[["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "auroc_macro", "ece"]].round(3))
        print(result.per_class()[["support", "precision", "recall", "f1"]].round(3).to_string())
        for fold in result.report.folds:
            print(fold.fold, fold.test_subjects, fold.best_params)
        print(f"results: {self.out.resolve()}")


if __name__ == "__main__":
    CliApp.run(TuningDemo)
