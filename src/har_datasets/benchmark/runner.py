"""Run experiments and suites, and keep every result on disk."""

from __future__ import annotations

import json
import platform
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

import har_datasets
from har_datasets.benchmark.config import Experiment, Suite
from har_datasets.core import Cache, Windows, results_dir
from har_datasets.datasets.registry import load
from har_datasets.evaluation import Evaluation, EvaluationReport, fit_evaluate
from har_datasets.logging import logger
from har_datasets.models import BASELINES, Component, build_model

#: in each experiment's directory: what was run (written last, so its presence means the results are complete) ...
EXPERIMENT_FILE = "experiment.json"
#: ... and why the latest attempt failed (removed when an attempt succeeds)
ERROR_FILE = "error.json"
#: the summary of every experiment saved for a suite, rebuilt after every run
SUMMARY_FILE = "summary.csv"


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


def experiment_windows(exp: Experiment, cache: Cache | None = None) -> Windows:
    """The windows an experiment evaluates on: its flow applied to its dataset, reusing any cached prefix.

    Args:
        exp: The experiment.
        cache: Cache to use; a default on-disk cache when None.

    Returns:
        The (fingerprinted) windows.
    """
    return exp.flow(load(exp.dataset), cache=cache if cache is not None else Cache())


def feasible_strategy(strategy: str, windows: Windows) -> str:
    """``strategy``, or ``loso`` for a ``kfold-<k>`` strategy on windows of fewer than ``k`` subjects."""
    m = re.fullmatch(r"kfold(?:-(\d+))?", strategy)
    n_subjects = len(np.unique(windows.subjects))
    if m is not None and n_subjects < (k := int(m.group(1) or 5)):
        logger.warning("Only {} subjects, fewer than the {} folds of {}: evaluating with loso", n_subjects, k, strategy)
        return "loso"
    return strategy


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
    windows = experiment_windows(exp, cache)
    spec = BASELINES[exp.model] if isinstance(exp.model, str) and exp.model in BASELINES else exp.model
    features: str | Component | None = exp.features
    if features is None and isinstance(spec, Component) and (parts := _split_features(spec)) is not None:
        features, spec = parts
    model = build_model(spec, fs=windows.fs, channel_names=windows.channel_names, seed=exp.seed)
    return fit_evaluate(
        windows, model, features=features, strategy=feasible_strategy(exp.strategy, windows),
        grid_search=exp.grid_search, inner_splits=exp.inner_splits, n_jobs=exp.n_jobs, cache=cache,
    )  # fmt: skip


def save_result(exp: Experiment, ev: Evaluation, out: Path, seconds: float) -> dict[str, object]:
    """Write ``results.json``, ``predictions.parquet`` and ``experiment.json``; return the summary row.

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
    ev.save(d)
    meta = {
        "experiment": exp.model_dump(mode="json"),
        "har_datasets_version": har_datasets.__version__,
        "python": platform.python_version(),
        "finished": datetime.now(UTC).isoformat(),
        "seconds": seconds,
    }
    (d / EXPERIMENT_FILE).write_text(json.dumps(meta, indent=2))
    (d / ERROR_FILE).unlink(missing_ok=True)
    return _row(_identity(meta["experiment"], d), ev.report, seconds)


def save_failure(exp: Experiment, exc: BaseException, out: Path) -> dict[str, object]:
    """Record why an experiment failed (in its directory, so the summary keeps it); return the summary row."""
    d = out / exp.id
    d.mkdir(parents=True, exist_ok=True)
    meta = {"experiment": exp.model_dump(mode="json"), "error": repr(exc), "finished": datetime.now(UTC).isoformat()}
    (d / ERROR_FILE).write_text(json.dumps(meta, indent=2))
    return {**_identity(meta["experiment"], d), "error": meta["error"]}


def _identity(config: object, directory: Path) -> dict[str, object]:
    """The id, dataset, flow, model and strategy columns of an experiment saved as JSON in ``directory``.

    The id is recomputed, so results saved under an older id of the same experiment count as that experiment.
    Configurations this version cannot read any more keep their directory name as id.
    """
    try:
        exp = Experiment.model_validate(config)
    except ValidationError:
        raw = config if isinstance(config, dict) else {}
        model = raw.get("model")
        label = model if isinstance(model, str) else str((model or {}).get("name") or (model or {}).get("class"))
        return {"id": directory.name, "dataset": raw.get("dataset"), "flow": raw.get("flow_name"), "model": label,
                "strategy": raw.get("strategy")}  # fmt: skip
    return {"id": exp.id, "dataset": exp.dataset, "flow": exp.flow_name, "model": exp.model_name,
            "strategy": exp.strategy}  # fmt: skip


def _row(identity: dict[str, object], report: EvaluationReport, seconds: float) -> dict[str, object]:
    """A summary row: the experiment, the size of its data, and every overall metric (mean, std, pooled)."""
    subjects = {s for fold in report.folds for s in (*fold.train_subjects, *fold.test_subjects)}
    row: dict[str, object] = {
        **identity,
        "evaluated_as": report.strategy,
        "n_folds": len(report.folds),
        "n_subjects": len(subjects),
        "n_classes": len(report.classes),
        "n_windows": report.provenance.n_windows if report.provenance is not None else None,
        "fit_seconds": round(sum(fold.fit_seconds for fold in report.folds), 1),
        "seconds": round(seconds, 1),
    }
    pooled = report.pooled.flat()
    for metric, stats in report.across_folds.items():
        value = pooled.get(metric)
        row[f"{metric}_mean"] = float("nan") if stats.mean is None else stats.mean
        row[f"{metric}_std"] = float("nan") if stats.std is None else stats.std
        row[f"{metric}_pooled"] = float("nan") if value is None else value
    return row


def _saved_row(directory: Path) -> tuple[str, dict[str, object]] | None:
    """The summary row of one experiment directory, with when it finished (None if it holds no attempt)."""
    failed, done = directory / ERROR_FILE, directory / EXPERIMENT_FILE
    if failed.exists():
        meta = json.loads(failed.read_text())
        return meta["finished"], {**_identity(meta["experiment"], directory), "error": meta["error"]}
    if done.exists():
        meta = json.loads(done.read_text())
        report = EvaluationReport.load(directory / "results.json")
        return meta["finished"], _row(_identity(meta["experiment"], directory), report, meta["seconds"])
    return None


def collect_summary(out: Path) -> pd.DataFrame:
    """The summary table of every experiment saved under a suite's directory, whichever run produced it.

    Each experiment appears once, with its latest attempt: its results, or why it failed.

    Args:
        out: The suite's output directory (``<out_root>/<suite name>``).

    Returns:
        One row per experiment, sorted by dataset, flow, model and strategy.
    """
    latest: dict[object, tuple[str, dict[str, object]]] = {}
    for directory in sorted(p for p in out.iterdir() if p.is_dir()) if out.is_dir() else []:
        saved = _saved_row(directory)
        if saved is not None and (saved[1]["id"] not in latest or saved[0] > latest[saved[1]["id"]][0]):
            latest[saved[1]["id"]] = saved
    rows = [row for _, row in latest.values()]
    if not rows:
        return pd.DataFrame(columns=["id", "dataset", "flow", "model", "strategy"])
    df = pd.DataFrame(rows)
    return df.sort_values(["dataset", "flow", "model", "strategy", "id"], key=lambda c: c.astype(str),
                          ignore_index=True)  # fmt: skip


def run_suite(
    suite: Suite, out_root: Path | None = None, skip_existing: bool = True, cache: Cache | None = None
) -> pd.DataFrame:
    """Run every experiment of a suite, writing results under ``out_root/<suite.name>/``.

    Failures are logged and recorded, not raised, so one broken experiment does not stop the suite.
    ``summary.csv`` is rebuilt from every experiment saved in the suite's directory, so running a subset (or
    rerunning one) never drops the others from it.

    Args:
        suite: The suite.
        out_root: Root results directory (default ``<data_home>/results/benchmark``).
        skip_existing: Skip experiments whose results already exist (those that failed last time run again).
        cache: Cache for windows and features, shared by the experiments (default: an on-disk cache).

    Returns:
        The suite summary table (also written to ``summary.csv``).
    """
    out = (out_root if out_root is not None else results_dir("benchmark")) / suite.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "suite.json").write_text(suite.model_dump_json(indent=2))
    experiments = suite.experiments()
    cache = cache if cache is not None else Cache()  # shared: experiments on one dataset and flow reuse windows
    for i, exp in enumerate(experiments, 1):
        logger.info("[{}/{}] {}", i, len(experiments), exp.id)
        d = out / exp.id
        if skip_existing and (d / EXPERIMENT_FILE).exists() and not (d / ERROR_FILE).exists():
            logger.info("Skipping {} (results exist)", exp.id)
            continue
        start = time.perf_counter()
        try:
            ev = run_experiment(exp, cache)
        except Exception as exc:
            logger.exception("Experiment {} failed", exp.id)
            save_failure(exp, exc, out)
            continue
        save_result(exp, ev, out, time.perf_counter() - start)
    summary = collect_summary(out)
    path = out / SUMMARY_FILE
    summary.to_csv(path, index=False)
    logger.success("Suite {} finished: {}", suite.name, path)
    return summary
