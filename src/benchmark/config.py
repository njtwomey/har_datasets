"""Experiment and suite definitions (pydantic models, so they serialise to/from JSON)."""

from __future__ import annotations

import hashlib
import itertools
import re

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from har_datasets.core.component import Component
from har_datasets.flows import Flow, get_flow


class Experiment(BaseModel):
    """One model evaluated on one dataset under one strategy.

    Attributes:
        dataset: Registered dataset name.
        flow: Preprocessing flow producing the windows.
        model: A baseline label (see :data:`har_datasets.models.BASELINES`) or any estimator as a
            :class:`~har_datasets.core.component.Component`.
        strategy: Evaluation strategy (``loso``, ``kfold-5``, ``predefined``, ...).
        features: Feature preset name or component computed for ``model`` (None: ``model`` takes raw windows,
            or is a baseline / pipeline that includes its own features).
        grid_search: Parameter grid tuned inside every training fold (subject-wise inner CV).
        inner_splits: Inner folds for the grid search.
        seed: Random seed (injected as ``random_state`` where accepted).
        n_jobs: Folds evaluated in parallel.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    flow: Flow = Field(default_factory=lambda: get_flow("standard"))
    model: str | Component = "rf_hand_crafted"
    strategy: str = "loso"
    features: str | Component | None = None
    grid_search: dict[str, list[JsonValue]] | None = None
    inner_splits: int = 3
    seed: int = 0
    n_jobs: int = 1

    @property
    def model_name(self) -> str:
        """Model label for tables: the baseline label or the component's label."""
        return self.model if isinstance(self.model, str) else self.model.label

    @property
    def id(self) -> str:
        """Stable, human-readable identifier including a short hash of the full config."""
        digest = hashlib.sha1(self.model_dump_json().encode()).hexdigest()[:8]
        label = re.sub(r"[^\w.-]+", "_", self.model_name)
        return f"{self.dataset}__{label}__{self.strategy}__{digest}"


class Suite(BaseModel):
    """A grid of experiments sharing a flow: datasets x models x strategies.

    Attributes:
        name: Suite name; results are written under ``<data_home>/results/benchmark/<name>/``.
        datasets: Dataset names.
        models: Baseline labels and/or component specs (give components a ``name`` for readable tables).
        strategies: Evaluation strategy names.
        flow: Shared preprocessing flow.
        dataset_flows: Per-dataset flow overrides (e.g. a session filter for REALDISP).
        grid_searches: Parameter grids keyed by model label, tuned inside every training fold.
        n_jobs: Folds evaluated in parallel.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    datasets: list[str]
    models: list[str | Component]
    strategies: list[str] = Field(default_factory=lambda: ["loso"])
    flow: Flow = Field(default_factory=lambda: get_flow("standard"))
    dataset_flows: dict[str, Flow] = Field(default_factory=dict)
    grid_searches: dict[str, dict[str, list[JsonValue]]] = Field(default_factory=dict)
    n_jobs: int = 1

    def experiments(self) -> list[Experiment]:
        """Expand the grid."""
        return [
            Experiment(
                dataset=d,
                flow=self.dataset_flows.get(d, self.flow),
                model=m,
                strategy=s,
                n_jobs=self.n_jobs,
                grid_search=self.grid_searches.get(m if isinstance(m, str) else m.label),
            )
            for d, m, s in itertools.product(self.datasets, self.models, self.strategies)
        ]
