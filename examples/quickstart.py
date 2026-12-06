"""Quickstart: the whole flow in about twenty lines.

Run with ``uv run python examples/quickstart.py --dataset usc_had`` (``--help`` lists the options).
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline

import har_datasets as hd
from har_datasets.features import SpectralFeatures, StatisticalFeatures
from har_datasets.flows import Flow, Resample, Select, Window


class Quickstart(BaseSettings):
    """Load a dataset, window it, and evaluate a model with leave-one-subject-out."""

    model_config = SettingsConfigDict(cli_kebab_case=True)

    dataset: str = Field("usc_had", description="Dataset name (see `har datasets`)")
    protocol: str = Field("loso", description="Evaluation protocol")
    n_estimators: int = Field(300, description="Trees in the random forest")

    def cli_cmd(self) -> None:
        """Run the example."""
        hd.enable_logging("INFO")

        # 1. A dataset is a set of continuous, uniformly sampled sessions with canonical channels/labels.
        ds = hd.load(self.dataset)
        print(ds)
        print("channels:", ds.channel_names)
        print(ds.class_durations().round(0).to_string())

        # 2. A Flow describes preprocessing declaratively: steps, then windowing.
        flow = Flow(
            steps=[Select(modalities=["acc", "gyro"]), Resample(fs=50)],
            window=Window(size=2.56, step=1.28),
        )
        windows = flow(ds)  # Windows: X (n, channels, time), y, subjects, ...
        print(windows, windows.X.shape)

        # 3. Any scikit-learn estimator taking (n, channels, time) works. Here: features, then a classifier.
        model = make_pipeline(
            FeatureUnion([("stats", StatisticalFeatures()), ("spectral", SpectralFeatures(fs=windows.fs))]),
            RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=-1, random_state=0),
        )

        # 4. Subject-wise evaluation with centralised metrics.
        result = hd.fit_evaluate(windows, model, strategy=self.protocol)
        print(result.summary().round(3).to_string())
        print(result.per_class().round(3).to_string())


if __name__ == "__main__":
    CliApp.run(Quickstart)
