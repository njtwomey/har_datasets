"""Execute experiments and persist their results."""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

import har_datasets
from benchmark.cache import cached_windows
from benchmark.config import Experiment, Suite
from har_datasets.core.cache import Cache
from har_datasets.core.component import Component
from har_datasets.core.config import results_dir
from har_datasets.evaluation.runner import Evaluation, fit_evaluate
from har_datasets.logging import logger
from har_datasets.models.baselines import BASELINES, build_model


def _split_features(spec: Component) -> tuple[Component, Component] | None:
    """Split a ``Pipeline`` component into (first step, rest) when the first step is a feature extractor."""
    steps = spec.params.get("steps")
    if not spec.target.endswith("Pipeline") or not isinstance(steps, list) or len(steps) < 2:
        return None
    first = steps[0]
    if not (isinstance(first, list) and len(first) == 2 and isinstance(first[1], dict)):
        return None
    features = Component.model_validate(first[1])
    rest = steps[1:]
    if len(rest) == 1 and isinstance(rest[0], list) and isinstance(rest[0][1], dict):
        return features, Component.model_validate(rest[0][1])
    return features, spec.model_copy(update={"params": {**spec.params, "steps": rest}})


def run_experiment(exp: Experiment, cache: Cache | None = None) -> Evaluation:
    """Window the data, build the model and evaluate it, reusing cached windows and features.

    When the model is a pipeline whose first step is a feature extractor, that step is passed to
    :func:`~har_datasets.evaluation.fit_evaluate` as ``features`` (computed once and cached when stateless), so
    grid-search keys name the remaining model's own parameters.

    Args:
        exp: The experiment.
        cache: Cache for windows and features; a default on-disk cache when None.

    Returns:
        The evaluation result.
    """
    logger.info("=== {} ===", exp.id)
    cache = cache if cache is not None else Cache()
    windows = cached_windows(exp.dataset, exp.flow, cache)
    spec = BASELINES[exp.model] if isinstance(exp.model, str) and exp.model in BASELINES else exp.model
    features: str | Component | None = exp.features
    if features is None and isinstance(spec, Component) and (parts := _split_features(spec)) is not None:
        features, spec = parts
    model = build_model(spec, fs=windows.fs, channel_names=windows.channel_names, seed=exp.seed)
    return fit_evaluate(
        windows, model, features=features, strategy=exp.strategy, grid_search=exp.grid_search,
        inner_splits=exp.inner_splits, n_jobs=exp.n_jobs, cache=cache,
    )  # fmt: skip


def save_result(exp: Experiment, ev: Evaluation, out: Path, seconds: float) -> dict[str, object]:
    """Write ``experiment.json``, ``results.json`` and ``predictions.parquet``; return the summary row.

    Args:
        exp: The experiment.
        ev: Its evaluation.
        out: Suite output directory.
        seconds: Wall time of the experiment.

    Returns:
        A flat summary row (config, mean / std over folds and pooled value of every overall metric).
    """
    d = out / exp.id
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "experiment": exp.model_dump(mode="json"),
        "har_datasets_version": har_datasets.__version__,
        "python": platform.python_version(),
        "finished": datetime.now(UTC).isoformat(),
        "seconds": seconds,
    }
    (d / "experiment.json").write_text(json.dumps(meta, indent=2))
    ev.save(d)
    summary = ev.summary()
    row: dict[str, object] = {"id": exp.id, "dataset": exp.dataset, "model": exp.model_name, "strategy": exp.strategy,
                              "n_folds": len(ev.report.folds), "seconds": round(seconds, 1)}  # fmt: skip
    for metric, mean, std, pooled in summary[["mean", "std", "pooled"]].itertuples():
        row[f"{metric}_mean"] = mean
        row[f"{metric}_std"] = std
        row[f"{metric}_pooled"] = pooled
    return row


def run_suite(suite: Suite, out_root: Path | None = None, skip_existing: bool = True) -> pd.DataFrame:
    """Run every experiment of a suite, writing results under ``out_root/<suite.name>/``.

    Failures are logged and recorded, not raised, so one broken experiment does not stop the suite.

    Args:
        suite: The suite.
        out_root: Root results directory (default ``<data_home>/results/benchmark``).
        skip_existing: Skip experiments whose results already exist.

    Returns:
        The suite summary table (also written to ``summary.csv``).
    """
    out = (out_root if out_root is not None else results_dir("benchmark")) / suite.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "suite.json").write_text(suite.model_dump_json(indent=2))
    rows: list[dict[str, object]] = []
    experiments = suite.experiments()
    cache = Cache()  # shared, so experiments on the same dataset/flow reuse windows and features
    for i, exp in enumerate(experiments, 1):
        logger.info("[{}/{}] {}", i, len(experiments), exp.id)
        done = out / exp.id / "experiment.json"
        if skip_existing and done.exists():
            logger.info("Skipping {} (results exist)", exp.id)
            continue
        start = time.perf_counter()
        try:
            ev = run_experiment(exp, cache)
        except Exception as exc:
            logger.exception("Experiment {} failed", exp.id)
            rows.append({"id": exp.id, "dataset": exp.dataset, "model": exp.model_name, "strategy": exp.strategy,
                         "error": repr(exc)})  # fmt: skip
            continue
        rows.append(save_result(exp, ev, out, time.perf_counter() - start))
    new = pd.DataFrame(rows)
    path = out / "summary.csv"
    if path.exists() and skip_existing:
        old = pd.read_csv(path)
        new = pd.concat([old[~old["id"].isin(new.get("id", []))], new], ignore_index=True)
    new.to_csv(path, index=False)
    logger.success("Suite {} finished: {}", suite.name, path)
    return new
