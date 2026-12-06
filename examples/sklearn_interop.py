"""Windows are plain arrays, so the whole scikit-learn toolbox applies.

Run with ``uv run python examples/sklearn_interop.py``.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline

import har_datasets as hd
from har_datasets.evaluation import loso
from har_datasets.features import make_features
from har_datasets.flows import Flow


class SklearnExample(BaseSettings):
    """Cross-validation and hyper-parameter search with subject-wise splits."""

    model_config = SettingsConfigDict(cli_kebab_case=True)

    dataset: str = Field("usc_had", description="Dataset name")
    max_iter: int = Field(200, description="Boosting iterations")

    def cli_cmd(self) -> None:
        """Run the example."""
        hd.enable_logging("INFO")
        w = Flow()(hd.load(self.dataset))
        pipe = Pipeline(
            [
                ("features", make_features("hand_crafted", w.fs)),
                ("clf", HistGradientBoostingClassifier(max_iter=self.max_iter)),
            ]
        )

        # Explicit protocol splits work anywhere scikit-learn takes cv=.
        scores = cross_val_score(pipe, w.X, w.y, cv=loso(w), scoring="f1_macro", n_jobs=-1)
        print(f"LOSO f1_macro: {scores.mean():.3f} ± {scores.std():.3f}")

        # Or pass groups=w.groups to any group-aware splitter.
        search = GridSearchCV(
            pipe,
            {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]},
            cv=GroupKFold(n_splits=3),
            scoring="f1_macro",
            n_jobs=-1,
        )
        search.fit(w.X, w.y, groups=w.groups)
        print("best params:", search.best_params_, f"score={search.best_score_:.3f}")


if __name__ == "__main__":
    CliApp.run(SklearnExample)
