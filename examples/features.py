"""Feature extraction modules, separately and combined.

Run with ``uv run python examples/features.py``.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline

import har_datasets as hd
from har_datasets import features as F
from har_datasets.flows import Flow


class FeaturesExample(BaseSettings):
    """Compare feature families on one dataset."""

    model_config = SettingsConfigDict(cli_kebab_case=True)

    dataset: str = Field("usc_had", description="Dataset name")
    protocol: str = Field("kfold-5", description="Evaluation protocol")
    n_estimators: int = Field(200, description="Trees in each random forest")

    def cli_cmd(self) -> None:
        """Run the example."""
        hd.enable_logging("INFO")
        w = Flow()(hd.load(self.dataset))
        names = w.channel_names
        families = {
            "statistical": F.StatisticalFeatures(channel_names=names),
            "spectral": F.SpectralFeatures(fs=w.fs, channel_names=names),
            "autoregressive": F.AutoregressiveFeatures(order=4, channel_names=names),
            "autocorrelation": F.AutocorrelationFeatures(fs=w.fs, channel_names=names),
            "correlation": F.CorrelationFeatures(scope="sensor", channel_names=names),
            "ecdf": F.ECDFFeatures(channel_names=names),
        }
        for name, extractor in families.items():
            n_features = extractor.fit(w.X[:10]).transform(w.X[:10]).shape[1]
            model = make_pipeline(
                extractor, RandomForestClassifier(n_estimators=self.n_estimators, n_jobs=-1, random_state=0)
            )
            f1: float = hd.fit_evaluate(w, model, strategy=self.protocol).summary()["mean"].to_dict()["f1_macro"]
            print(f"{name:<16} {n_features:>5} features   f1_macro={f1:.3f}")

        union = FeatureUnion([(k, v) for k, v in families.items() if k != "ecdf"])
        union.fit(w.X[:10])
        print("union feature names (first 5):", union.get_feature_names_out()[:5])


if __name__ == "__main__":
    CliApp.run(FeaturesExample)
