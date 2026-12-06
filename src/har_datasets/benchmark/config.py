"""Experiments and suites: plain pydantic data, so they serialise to and from JSON."""

from __future__ import annotations

import hashlib
import itertools
import re

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from har_datasets.core.component import Component
from har_datasets.flows import AnyStep, Flow, get_flow

#: settings that change how an experiment runs or is labelled, but not what it computes: left out of its id's hash
_NOT_HASHED = {"n_jobs", "flow_name"}


def _label(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text)


class Experiment(BaseModel):
    """One model evaluated on one dataset under one strategy.

    Attributes:
        dataset: Registered dataset name.
        flow: Preprocessing flow producing the windows.
        flow_name: The flow's name in its suite, when the suite compares several flows (a label: part of
            :attr:`id`, not of its hash).
        model: A baseline label (see :data:`har_datasets.models.BASELINES`) or any estimator as a
            :class:`~har_datasets.core.component.Component`.
        strategy: Evaluation strategy (``loso``, ``kfold-5``, ``predefined``, ...). A ``kfold-<k>`` strategy on a
            dataset with fewer than ``k`` subjects runs as ``loso``.
        features: Feature preset name or component computed for ``model`` (None: ``model`` takes raw windows,
            or is a baseline / pipeline that includes its own features).
        grid_search: Parameter grid tuned inside every training fold (subject-wise inner CV).
        inner_splits: Inner folds for the grid search.
        seed: Random seed (injected as ``random_state`` where accepted).
        n_jobs: Folds evaluated in parallel (how it runs, not what it computes: not part of :attr:`id`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    flow: Flow = Field(default_factory=lambda: get_flow("standard"))
    flow_name: str | None = None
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
        """Stable, readable identifier: ``<dataset>__[<flow_name>__]<model>__<strategy>__<hash>``.

        The hash covers what is computed: every field but ``n_jobs`` and ``flow_name``.
        """
        digest = hashlib.sha1(self.model_dump_json(exclude=_NOT_HASHED).encode()).hexdigest()[:8]
        flow = f"{_label(self.flow_name)}__" if self.flow_name else ""
        return f"{self.dataset}__{flow}{_label(self.model_name)}__{self.strategy}__{digest}"


class Suite(BaseModel):
    """A grid of experiments: datasets x flows x models x strategies.

    Attributes:
        name: Suite name; results are written under ``<data_home>/results/benchmark/<name>/``.
        description: What the suite measures (shown by ``har bench list`` and in reports).
        datasets: Dataset names.
        models: Baseline labels and/or component specs (give components a ``name`` for readable tables).
        strategies: Evaluation strategy names.
        flow: The preprocessing flow, when the suite has one.
        flows: Several named flows to compare (instead of ``flow``); each experiment's id names its flow.
        dataset_flows: Per-dataset replacements of ``flow``.
        dataset_steps: Steps run first on a dataset, before any flow's steps (e.g. REALDISP's ideal placement).
        features: Features computed for every model (see :attr:`Experiment.features`).
        grid_searches: Parameter grids keyed by model label, tuned inside every training fold.
        n_jobs: Folds evaluated in parallel.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str = ""
    datasets: list[str]
    models: list[str | Component]
    strategies: list[str] = Field(default_factory=lambda: ["loso"])
    flow: Flow = Field(default_factory=lambda: get_flow("standard"))
    flows: dict[str, Flow] = Field(default_factory=dict)
    dataset_flows: dict[str, Flow] = Field(default_factory=dict)
    dataset_steps: dict[str, list[AnyStep]] = Field(default_factory=dict)
    features: str | Component | None = None
    grid_searches: dict[str, dict[str, list[JsonValue]]] = Field(default_factory=dict)
    n_jobs: int = 1

    def _flows(self, dataset: str) -> list[tuple[str | None, Flow]]:
        """The (name, flow) pairs run on ``dataset``, with its own steps first."""
        named: list[tuple[str | None, Flow]] = (
            list(self.flows.items()) if self.flows else [(None, self.dataset_flows.get(dataset, self.flow))]
        )
        first = self.dataset_steps.get(dataset)
        if not first:
            return named
        return [(name, f.model_copy(update={"steps": [*first, *f.steps]})) for name, f in named]

    def experiments(self) -> list[Experiment]:
        """Expand the grid (dataset by dataset, so each dataset's windows are made once)."""
        return [
            Experiment(
                dataset=d,
                flow=flow,
                flow_name=flow_name,
                model=m,
                strategy=s,
                features=self.features,
                n_jobs=self.n_jobs,
                grid_search=self.grid_searches.get(m if isinstance(m, str) else m.label),
            )
            for d in self.datasets
            for (flow_name, flow), m, s in itertools.product(self._flows(d), self.models, self.strategies)
        ]
