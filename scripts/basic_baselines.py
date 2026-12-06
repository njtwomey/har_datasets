"""Run simple baseline benchmarks across all prepared HAR datasets.

Provides pre-cooked preprocessing patterns (e.g. ``acc_only``, ``acc_magnitude``, ``acc_gyro``,
``all_imu``, ``all_sensors``, ``free_living``), simple feature sets, and fast linear/baseline models
(``logreg``, ``logreg_balanced``, ``sgd``, ``sgd_hinge``) evaluated with subject-wise cross-validation.

Windows and stateless feature matrices are stored in the content-addressed :class:`~har_datasets.core.cache.Cache`
so repeated runs and model comparisons reuse them automatically. Full per-run evaluation artefacts
(``results.json``, ``predictions.parquet``, ``run.json``) are saved under ``--out`` and summarised as
CSV (``<out>/summary.csv``) and Markdown (``<out>/summary.md`` unless ``--markdown`` says otherwise).

The summaries are rebuilt from the saved run directories after every run, so an interrupted invocation never
loses them. They describe every run saved under ``--out`` for the current feature preset, seed and strategy
(any dataset, pattern or model, requested ones first), not only the runs requested this time, so running a
subset never shrinks them. ``--compile-only`` rebuilds them without running anything.

Usage::

    uv run scripts/basic_baselines.py
    uv run scripts/basic_baselines.py --patterns '["acc_only","acc_gyro"]' --models '["logreg","sgd"]'
    uv run scripts/basic_baselines.py --markdown docs/results/logistic_regression.md
    uv run scripts/basic_baselines.py --compile-only
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.core.cache import Cache
from har_datasets.core.config import LogLevel, results_dir
from har_datasets.core.windows import Windows
from har_datasets.datasets.registry import get_builder, list_datasets
from har_datasets.evaluation.runner import Classifier, Evaluation, fit_evaluate
from har_datasets.features.compute import compute_features
from har_datasets.features.spec import PRESETS
from har_datasets.flows import AddMagnitude, Filter, Flow, Resample, Select, Window
from har_datasets.logging import enable_logging, logger

#: Standard UCI-HAR windowing convention used by the 50 Hz patterns.
_STD_WINDOW = Window(size=2.56, step=1.28)

#: Accelerometer modalities across the catalogue (``ku_har`` provides gravity-removed ``acc_body``).
_ACC_MODALITIES = ["acc", "acc_body"]

#: Pre-cooked preprocessing patterns that work across all registered datasets.
PATTERNS: dict[str, Flow] = {
    "acc_only": Flow(
        description="Accelerometer only (acc / acc_body) at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Select(modalities=_ACC_MODALITIES), Resample(fs=50)],
        window=_STD_WINDOW,
    ),
    "acc_magnitude": Flow(
        description="Orientation-invariant accelerometer vector magnitude at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[
            Select(modalities=_ACC_MODALITIES),
            Resample(fs=50),
            AddMagnitude(modalities=_ACC_MODALITIES),
            Select(axes=["norm"]),
        ],
        window=_STD_WINDOW,
    ),
    "acc_gyro": Flow(
        description="Accelerometer + gyroscope (where available) at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Select(modalities=[*_ACC_MODALITIES, "gyro"]), Resample(fs=50)],
        window=_STD_WINDOW,
    ),
    "all_imu": Flow(
        description="All IMU channels (acc, gyro, mag where available) at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Select(modalities=[*_ACC_MODALITIES, "gyro", "mag"]), Resample(fs=50)],
        window=_STD_WINDOW,
    ),
    "all_sensors": Flow(
        description="All sensor channels at 50 Hz, 2.56 s windows (50% overlap).",
        steps=[Resample(fs=50)],
        window=_STD_WINDOW,
    ),
    "free_living": Flow(
        description="Accelerometer only at 30 Hz, 10 s non-overlapping windows (free-living convention).",
        steps=[Select(modalities=_ACC_MODALITIES), Resample(fs=30)],
        window=Window(size=10.0, step=10.0),
    ),
}


def _make_logreg(seed: int) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed),
    )


def _make_logreg_balanced(seed: int) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=seed),
    )


def _make_sgd(seed: int) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, tol=1e-3, random_state=seed),
    )


def _make_sgd_hinge(seed: int) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="hinge", alpha=1e-4, max_iter=1000, tol=1e-3, random_state=seed),
    )


#: Built-in simple baseline models: name -> (short description, factory(seed)).
MODELS: dict[str, tuple[str, Callable[[int], BaseEstimator]]] = {
    "logreg": ("StandardScaler + LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')", _make_logreg),
    "logreg_balanced": (
        "StandardScaler + LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', class_weight='balanced')",
        _make_logreg_balanced,
    ),
    "sgd": ("StandardScaler + SGDClassifier(loss='log_loss', alpha=1e-4, max_iter=1000)", _make_sgd),
    "sgd_hinge": ("StandardScaler + SGDClassifier(loss='hinge', alpha=1e-4, max_iter=1000)", _make_sgd_hinge),
}


class RunSpec(BaseModel):
    """Immutable specification of a single baseline run (used to derive a stable directory id)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    pattern: str
    flow: Flow
    features: str
    model: str
    strategy: str
    seed: int = 0

    @property
    def run_id(self) -> str:
        """Stable, readable identifier with a short config hash."""
        digest = hashlib.sha1(self.model_dump_json().encode()).hexdigest()[:8]
        return f"{self.dataset}__{self.pattern}__{self.features}__{self.model}__{self.strategy}__{digest}"


def is_prepared(dataset: str) -> bool:
    """Return True if the processed parquet and metadata already exist locally."""
    d = get_builder(dataset).processed_dir
    return (d / "dataset.json").exists() and (d / "data.parquet").exists()


def dataset_flow(dataset: str, pattern: str, *, ideal_realdisp: bool = True) -> Flow:
    """Return the flow for ``(dataset, pattern)``, applying dataset-specific benchmark filters."""
    try:
        base = PATTERNS[pattern]
    except KeyError:
        raise KeyError(f"Unknown pattern {pattern!r}; available: {sorted(PATTERNS)}") from None
    if dataset == "realdisp" and ideal_realdisp:
        return base.model_copy(update={"steps": [Filter(where={"scenario": "ideal"}), *base.steps]})
    return base


def resolve_strategy(strategy: str, n_subjects: int) -> str:
    """Fallback ``kfold-<k>`` to ``loso`` when a dataset has fewer than ``k`` subjects."""
    if m := re.fullmatch(r"kfold(?:-(\d+))?", strategy):
        k = int(m.group(1) or 5)
        if n_subjects < k:
            logger.warning(
                "Strategy {} requests {} folds but dataset has only {} subjects; falling back to loso",
                strategy,
                k,
                n_subjects,
            )
            return "loso"
    return strategy


def _summary_row(
    spec: RunSpec,
    ev: Evaluation,
    *,
    n_subjects: int,
    n_classes: int,
    n_windows: int,
    n_channels: int,
    n_features: int,
    modalities: str,
    seconds: float,
) -> dict[str, object]:
    """Build one flat summary row from an evaluation."""
    summary = ev.summary()
    fit_s = float(sum(f.fit_seconds for f in ev.report.folds))
    row: dict[str, object] = {
        "run_id": spec.run_id,
        "dataset": spec.dataset,
        "pattern": spec.pattern,
        "features": spec.features,
        "model": spec.model,
        "strategy": ev.report.strategy,
        "n_subjects": n_subjects,
        "n_classes": n_classes,
        "n_windows": n_windows,
        "n_channels": n_channels,
        "n_features": n_features,
        "modalities": modalities,
        "n_folds": len(ev.report.folds),
        "fit_seconds": round(fit_s, 2),
        "total_seconds": round(seconds, 2),
    }
    for metric, mean, std, pooled in summary[["mean", "std", "pooled"]].itertuples():
        row[f"{metric}_mean"] = mean
        row[f"{metric}_std"] = std
        row[f"{metric}_pooled"] = pooled
    return row


def _save_run(
    out_dir: Path,
    spec: RunSpec,
    ev: Evaluation,
    meta_extra: dict[str, object],
    row: dict[str, object],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "spec": spec.model_dump(mode="json"),
        "har_datasets_version": hd.__version__,
        "python": platform.python_version(),
        "finished": datetime.now(UTC).isoformat(),
        **meta_extra,
        "summary_row": row,
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2))
    ev.save(out_dir)


def _load_cached_row(out_dir: Path) -> dict[str, object] | None:
    meta_path = out_dir / "run.json"
    if not meta_path.exists():
        return None
    data = json.loads(meta_path.read_text())
    row = data.get("summary_row")
    return row if isinstance(row, dict) else None


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temporary file, so a crash never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _ordered(requested: Iterable[str], known: Iterable[str], present: set[str]) -> list[str]:
    """Names in ``present``: requested ones first (in order), then the rest in ``known`` (registry) order."""
    return [name for name in dict.fromkeys([*requested, *known]) if name in present]


def _as_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int | float | np.floating | np.integer):
        f = float(val)
        return None if np.isnan(f) else f
    return None


def _as_int(val: object) -> int:
    f = _as_float(val)
    return 0 if f is None else int(f)


def _fmt_pm(mean: object, std: object, *, bold: bool = False) -> str:
    m, sd = _as_float(mean), _as_float(std)
    if m is None:
        return "-"
    s = f"{m:.3f}" if sd is None else f"{m:.3f} ± {sd:.3f}"
    return f"**{s}**" if bold else s


def _fmt_num(val: object, decimals: int = 3) -> str:
    f = _as_float(val)
    return "-" if f is None else f"{f:.{decimals}f}"


def _pivot_table(df: pd.DataFrame, col_key: str, metric: str, col_order: list[str]) -> str:
    """Dataset-by-column table of ``mean ± std`` for ``metric`` with best per row in bold and macro average row."""
    sub = df.dropna(subset=[f"{metric}_mean"])
    mean = sub.pivot_table(index="dataset", columns=col_key, values=f"{metric}_mean")
    std = sub.pivot_table(index="dataset", columns=col_key, values=f"{metric}_std").reindex_like(mean)
    cols = [c for c in col_order if c in mean.columns]
    mean, std = mean[cols], std[cols]
    lines = [
        "| Dataset | " + " | ".join(cols) + " |",
        "| --- | " + " | ".join("---:" for _ in cols) + " |",
    ]
    for ds in mean.index:
        vals = [float(mean.loc[ds, c]) if not pd.isna(mean.loc[ds, c]) else float("nan") for c in cols]
        best = float(np.nanmax(vals)) if any(not np.isnan(v) for v in vals) else float("nan")
        cells = [
            _fmt_pm(
                None if pd.isna(mean.loc[ds, c]) else float(mean.loc[ds, c]),
                None if pd.isna(std.loc[ds, c]) else float(std.loc[ds, c]),
                bold=(not np.isnan(best) and not pd.isna(mean.loc[ds, c]) and float(mean.loc[ds, c]) == best),
            )
            for c in cols
        ]
        lines.append(f"| `{ds}` | " + " | ".join(cells) + " |")
    # Macro average across datasets
    avg_vals = [float(mean[c].mean()) for c in cols]
    best_avg = float(np.nanmax(avg_vals)) if avg_vals else float("nan")
    avg_cells = [f"**{v:.3f}**" if v == best_avg else f"{v:.3f}" if not np.isnan(v) else "-" for v in avg_vals]
    lines.append("| **Mean across datasets** | " + " | ".join(avg_cells) + " |")
    return "\n".join(lines)


def _detail_table(df: pd.DataFrame) -> str:
    """Detailed per-dataset metrics table for a single (pattern, model) slice."""
    header = (
        "| Dataset | Subj | Cls | Windows | Ch | Feats | Folds | Accuracy | Bal. Acc | F1 Macro | F1 Weighted | "
        "AUROC Macro | Fit (s) |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for r in df.sort_values("dataset").to_dict(orient="records"):
        n_folds = _as_int(r["n_folds"])
        folds_str = f"{n_folds}" if r["strategy"] != "loso" else f"{n_folds} (LOSO)"
        lines.append(
            f"| `{r['dataset']}` | {_as_int(r['n_subjects'])} | {_as_int(r['n_classes'])} | "
            f"{_as_int(r['n_windows']):,} | {_as_int(r['n_channels'])} | {_as_int(r['n_features']):,} | {folds_str} | "
            f"{_fmt_pm(r.get('accuracy_mean'), r.get('accuracy_std'))} | "
            f"{_fmt_pm(r.get('balanced_accuracy_mean'), r.get('balanced_accuracy_std'))} | "
            f"{_fmt_pm(r.get('f1_macro_mean'), r.get('f1_macro_std'))} | "
            f"{_fmt_pm(r.get('f1_weighted_mean'), r.get('f1_weighted_std'))} | "
            f"{_fmt_pm(r.get('auroc_macro_mean'), r.get('auroc_macro_std'))} | "
            f"{_fmt_num(r.get('fit_seconds'), 1)} |"
        )
    lines.append(
        f"| **Mean** | {df['n_subjects'].mean():.1f} | {df['n_classes'].mean():.1f} | "
        f"{int(df['n_windows'].sum()):,} (total) | {df['n_channels'].mean():.1f} | {df['n_features'].mean():.0f} | - | "
        f"**{df['accuracy_mean'].mean():.3f}** | **{df['balanced_accuracy_mean'].mean():.3f}** | "
        f"**{df['f1_macro_mean'].mean():.3f}** | **{df['f1_weighted_mean'].mean():.3f}** | "
        f"**{df['auroc_macro_mean'].mean():.3f}** | {df['fit_seconds'].sum():.1f} (total) |"
    )
    return "\n".join(lines)


def render_markdown(
    df: pd.DataFrame,
    *,
    patterns: list[str],
    models: list[str],
    features: str,
    strategy: str,
    ideal_realdisp: bool,
) -> str:
    """Render a structured Markdown report from the benchmark summary table."""
    ok = df[df["error"].isna()] if "error" in df.columns else df
    failed = df[df["error"].notna()] if "error" in df.columns else df.iloc[0:0]
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    primary_model = models[0]
    primary_pattern = patterns[0]

    lines: list[str] = [
        "# Basic Baseline Benchmarks (Logistic Regression)",
        "",
        f"Generated by `scripts/basic_baselines.py` on {generated} using `har-datasets` {hd.__version__}.",
        "",
        "## Setup",
        "",
        f"- **Datasets**: {ok['dataset'].nunique()} prepared datasets"
        + (" (`realdisp` filtered to `scenario='ideal'` per benchmark convention)." if ideal_realdisp else "."),
        f"- **Features**: `{features}` preset (stateless per-window features, cached on disk via "
        "`har_datasets.Cache`).",
        f"- **Cross-validation**: subject-wise `{strategy}` (datasets with fewer subjects than folds "
        "automatically use `loso`).",
        "- **Scaling**: `StandardScaler` fitted strictly inside each training fold (no leakage).",
        "- **Models**:",
    ]
    for m in models:
        desc = MODELS[m][0] if m in MODELS else m
        lines.append(f"  - `{m}`: {desc}")
    lines += ["", "- **Pre-cooked patterns**:"]
    for p in patterns:
        desc = PATTERNS[p].description if p in PATTERNS else p
        lines.append(f"  - `{p}`: {desc}")

    lines += [
        "",
        "```bash",
        "uv run scripts/basic_baselines.py "
        f"--patterns '{json.dumps(patterns)}' "
        f"--models '{json.dumps(models)}' "
        f"--features {features} "
        f"--strategy {strategy} "
        "--markdown docs/results/logistic_regression.md",
        "```",
        "",
    ]

    # 1. Cross-pattern comparison for the primary model
    if len(patterns) > 1:
        sub_m = ok[ok["model"] == primary_model]
        lines += [
            f"## Pattern Comparison (`{primary_model}`, Macro F1)",
            "",
            "Cells show `mean ± std` of macro F1 across subject-wise folds; best pattern per dataset in **bold**.",
            "",
            _pivot_table(sub_m, "pattern", "f1_macro", patterns),
            "",
            f"### Pattern Comparison (`{primary_model}`, Accuracy)",
            "",
            _pivot_table(sub_m, "pattern", "accuracy", patterns),
            "",
        ]

    # 2. Model comparison on the primary pattern
    if len(models) > 1:
        sub_p = ok[ok["pattern"] == primary_pattern]
        lines += [
            f"## Model Comparison (`{primary_pattern}`, Macro F1)",
            "",
            "Cells show `mean ± std` of macro F1 across subject-wise folds; best model per dataset in **bold**.",
            "",
            _pivot_table(sub_p, "model", "f1_macro", models),
            "",
        ]

    # 3. Detailed per-dataset breakdown for each pattern (primary model)
    for p in patterns:
        sub = ok[(ok["model"] == primary_model) & (ok["pattern"] == p)]
        if sub.empty:
            continue
        lines += [
            f"## Detailed Results: `{primary_model}` on `{p}`",
            "",
            f"*{PATTERNS[p].description}*",
            "",
            _detail_table(sub),
            "",
        ]

    # 4. Detailed breakdown for secondary models on primary pattern
    for m in models[1:]:
        sub = ok[(ok["model"] == m) & (ok["pattern"] == primary_pattern)]
        if sub.empty:
            continue
        lines += [
            f"## Detailed Results: `{m}` on `{primary_pattern}`",
            "",
            f"*{MODELS[m][0]}*",
            "",
            _detail_table(sub),
            "",
        ]

    # 5. Notes & any failures
    lines += [
        "## Notes",
        "",
        "- **Modality compatibility**: `ku_har` provides gravity-removed body acceleration (`acc_body`) rather than "
        "raw `acc`, so accelerometer patterns select `['acc', 'acc_body']`. On accelerometer-only datasets, "
        "`acc_gyro` evaluates the same channels as `acc_only`.",
        "- **Subject counts**: `opportunity` and `opportunity_gestures` have 4 subjects, so `kfold-5` automatically "
        "falls back to 4-fold `loso`.",
        "- **Undefined fold metrics**: In `daphnet_fog`, two subjects never experience freezing of gait; "
        "`har_datasets` marks undefined fold metrics (such as single-class AUROC) as `null` rather than `NaN` "
        "and averages over valid folds.",
        "- **Metric definitions**: Macro/weighted metrics average over classes present in each test fold; all values "
        "are subject-wise out-of-fold estimates.",
        "",
    ]

    if not failed.empty:
        lines += ["## Failed Runs", "", "| Dataset | Pattern | Model | Error |", "| --- | --- | --- | --- |"]
        for r in failed.itertuples():
            lines.append(f"| `{r.dataset}` | `{r.pattern}` | `{r.model}` | `{r.error}` |")
        lines.append("")

    return "\n".join(lines)


class BasicBaselines(BaseSettings):
    """Run simple cached baseline models across all prepared HAR datasets."""

    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_kebab_case=True,
        cli_implicit_flags=True,
        env_prefix="HAR_",
        env_file=".env",
        extra="ignore",
    )

    datasets: list[str] = Field(
        default_factory=list,
        description="Datasets to benchmark (default: all prepared datasets)",
    )
    patterns: list[str] = Field(
        default_factory=lambda: ["acc_only", "acc_magnitude", "acc_gyro"],
        description=f"Pre-cooked preprocessing patterns: {sorted(PATTERNS)}",
    )
    features: str = Field(
        "hand_crafted",
        description=f"Feature preset name from har_datasets.features.PRESETS: {sorted(PRESETS)}",
    )
    models: list[str] = Field(
        default_factory=lambda: ["logreg", "sgd"],
        description=f"Baseline models to evaluate: {sorted(MODELS)}",
    )
    strategy: str = Field("kfold-5", description="Subject-wise CV strategy (kfold-<k>, loso, holdout, predefined)")
    seed: int = Field(0, description="Random seed for models")
    n_jobs: int = Field(1, description="Outer CV folds evaluated in parallel")
    persist_cache: Literal["none", "windows", "all"] = Field(
        "windows",
        description="On-disk cache persistence level (windows caches windows + feature matrices)",
    )
    ideal_realdisp: bool = Field(
        True,
        description="Filter realdisp to scenario='ideal' (standard benchmark convention)",
    )
    out: Path = Field(
        default_factory=lambda: results_dir("basic_baselines"),
        description="Output directory for run artefacts and summary.csv",
    )
    markdown: Path | None = Field(
        None,
        description="Path of the Markdown report (default: <out>/summary.md; e.g. docs/results/logistic_regression.md)",
    )
    rerun: bool = Field(False, description="Recompute runs even if saved results already exist")
    compile_only: bool = Field(
        False,
        description="Only rebuild summary.csv and the Markdown report from the runs saved under --out; run nothing",
    )
    only_prepared: bool = Field(
        True,
        description="Skip datasets that have not finished preparing locally (instead of triggering downloads)",
    )
    log_level: LogLevel = Field("INFO", description="Log level")

    def _resolve_datasets(self) -> list[str]:
        requested = self.datasets or list_datasets()
        if not self.only_prepared:
            return requested
        ready = [d for d in requested if is_prepared(d)]
        missing = [d for d in requested if d not in ready]
        if missing:
            logger.warning("Skipping unprepared datasets (still building?): {}", missing)
        return ready

    def _validate(self) -> None:
        bad_patterns = sorted(set(self.patterns) - set(PATTERNS))
        if bad_patterns:
            raise SystemExit(f"Unknown patterns {bad_patterns}; available: {sorted(PATTERNS)}")
        bad_models = sorted(set(self.models) - set(MODELS))
        if bad_models:
            raise SystemExit(f"Unknown models {bad_models}; available: {sorted(MODELS)}")
        if self.features not in PRESETS:
            raise SystemExit(f"Unknown feature preset {self.features!r}; available: {sorted(PRESETS)}")

    def _run_one(
        self,
        *,
        ds_name: str,
        pattern: str,
        flow: Flow,
        model_name: str,
        windows: Windows,
        F: np.ndarray,
        feat_names: list[str],
        eff_strategy: str,
        cache: Cache,
        step_label: str,
    ) -> dict[str, object]:
        t0 = time.perf_counter()
        spec = RunSpec(
            dataset=ds_name,
            pattern=pattern,
            flow=flow,
            features=self.features,
            model=model_name,
            strategy=eff_strategy,
            seed=self.seed,
        )
        logger.info("{} Running {}", step_label, spec.run_id)
        clf: Classifier = MODELS[model_name][1](self.seed)
        ev = fit_evaluate(
            windows,
            clf,
            features=F,
            strategy=eff_strategy,
            n_jobs=self.n_jobs,
            cache=cache,
        )
        elapsed = time.perf_counter() - t0
        mods = ",".join(sorted({c.modality for c in windows.channels}))
        row = _summary_row(
            spec,
            ev,
            n_subjects=len(np.unique(windows.subjects)),
            n_classes=len(ev.report.classes),
            n_windows=len(windows),
            n_channels=len(windows.channels),
            n_features=len(feat_names),
            modalities=mods,
            seconds=elapsed,
        )
        _save_run(
            self.out / spec.run_id,
            spec,
            ev,
            meta_extra={"feature_count": len(feat_names), "seconds": elapsed},
            row=row,
        )
        return row

    def _find_cached(self, ds_name: str, pattern: str, flow: Flow, model_name: str) -> dict[str, object] | None:
        return None if self.rerun else self._saved_row(ds_name, pattern, flow, model_name)

    def _saved_row(self, ds_name: str, pattern: str, flow: Flow, model_name: str) -> dict[str, object] | None:
        """Summary row of the saved run of this configuration (``--strategy`` preferred over its ``loso`` fallback)."""
        for strategy in dict.fromkeys([self.strategy, "loso"]):
            spec = RunSpec(
                dataset=ds_name,
                pattern=pattern,
                flow=flow,
                features=self.features,
                model=model_name,
                strategy=strategy,
                seed=self.seed,
            )
            if (row := _load_cached_row(self.out / spec.run_id)) is not None:
                return row
        return None

    @property
    def markdown_path(self) -> Path:
        """Where the Markdown report is written."""
        return self.markdown if self.markdown is not None else self.out / "summary.md"

    def _saved_rows(self) -> list[dict[str, object]]:
        """Summary rows of every saved run under ``--out`` for the current features, seed and strategy.

        Runs are looked up by their exact :class:`RunSpec` (as when skipping cached runs), for every dataset,
        pattern and model known to this script, so runs of outdated flows are not mixed in.
        """
        rows: list[dict[str, object]] = []
        for ds_name in dict.fromkeys([*self.datasets, *list_datasets()]):
            for pattern in dict.fromkeys([*self.patterns, *PATTERNS]):
                flow = dataset_flow(ds_name, pattern, ideal_realdisp=self.ideal_realdisp)
                found = (self._saved_row(ds_name, pattern, flow, m) for m in dict.fromkeys([*self.models, *MODELS]))
                rows.extend(row for row in found if row is not None)
        return rows

    def _write_summary(self, failures: list[dict[str, object]]) -> pd.DataFrame | None:
        """Rebuild ``summary.csv`` and the Markdown report from the saved runs plus this invocation's failures.

        Returns:
            The summary table, or None if there is nothing to summarise yet.
        """
        rows = self._saved_rows()
        done = {(r.get("dataset"), r.get("pattern"), r.get("model")) for r in rows}
        rows += [f for f in failures if (f.get("dataset"), f.get("pattern"), f.get("model")) not in done]
        if not rows:
            logger.warning("No saved runs under {} to summarise yet", self.out)
            return None
        df = pd.DataFrame(rows)
        csv_path = self.out / "summary.csv"
        _write_atomic(csv_path, df.to_csv(index=False))
        ok = df[df["error"].isna()] if "error" in df.columns else df
        if ok.empty:
            logger.warning("Wrote {} ({} failed runs, no Markdown report)", csv_path, len(df))
            return df
        present_patterns = {str(p) for p in ok["pattern"]}
        present_models = {str(m) for m in ok["model"]}
        md = render_markdown(
            df,
            patterns=_ordered(self.patterns, PATTERNS, present_patterns),
            models=_ordered(self.models, MODELS, present_models),
            features=self.features,
            strategy=self.strategy,
            ideal_realdisp=self.ideal_realdisp,
        )
        _write_atomic(self.markdown_path, md)
        logger.info("Updated {} and {} ({} runs)", csv_path, self.markdown_path, len(df))
        return df

    def _run_dataset(
        self, ds_name: str, cache: Cache, start_idx: int, total: int, failures: list[dict[str, object]]
    ) -> int:
        """Run (or skip, if saved) every pattern x model on one dataset, updating the summaries after each run.

        Returns:
            The index of the last run attempted.
        """
        idx = start_idx
        ds_loaded: hd.HARDataset | None = None

        for pattern in self.patterns:
            flow = dataset_flow(ds_name, pattern, ideal_realdisp=self.ideal_realdisp)
            windows: Windows | None = None
            F: np.ndarray | None = None
            feat_names: list[str] | None = None
            eff_strategy: str | None = None

            for model_name in self.models:
                idx += 1
                step_label = f"[{idx}/{total}]"
                if self._find_cached(ds_name, pattern, flow, model_name) is not None:
                    logger.info("{} Skipping {} ({} / {}) — cached", step_label, ds_name, pattern, model_name)
                    continue
                try:
                    if windows is None:
                        if ds_loaded is None:
                            ds_loaded = hd.load(ds_name)
                        windows = flow(ds_loaded, cache=cache)
                        eff_strategy = resolve_strategy(self.strategy, len(np.unique(windows.subjects)))
                        F, feat_names = compute_features(windows, self.features, cache=cache)
                    assert eff_strategy is not None and F is not None and feat_names is not None
                    self._run_one(
                        ds_name=ds_name,
                        pattern=pattern,
                        flow=flow,
                        model_name=model_name,
                        windows=windows,
                        F=F,
                        feat_names=feat_names,
                        eff_strategy=eff_strategy,
                        cache=cache,
                        step_label=step_label,
                    )
                except Exception as exc:
                    logger.exception("{} Failed {} / {} / {}", step_label, ds_name, pattern, model_name)
                    failures.append(
                        {
                            "dataset": ds_name,
                            "pattern": pattern,
                            "features": self.features,
                            "model": model_name,
                            "strategy": self.strategy,
                            "error": repr(exc),
                        }
                    )
                self._write_summary(failures)
        return idx

    def cli_cmd(self) -> None:
        """Execute all (dataset, pattern, model) baseline runs and write summary tables."""
        enable_logging(self.log_level)
        self._validate()

        if self.compile_only:
            df = self._write_summary([])
            if df is None:
                raise SystemExit(f"No saved runs found under {self.out}")
            _print_summary(df)
            return

        datasets = self._resolve_datasets()
        if not datasets:
            raise SystemExit("No prepared datasets found to benchmark.")

        self.out.mkdir(parents=True, exist_ok=True)
        cache = Cache(persist=self.persist_cache)
        total = len(datasets) * len(self.patterns) * len(self.models)
        logger.info(
            "Starting basic baselines: {} datasets x {} patterns x {} models = {} runs (features={}, strategy={})",
            len(datasets),
            len(self.patterns),
            len(self.models),
            total,
            self.features,
            self.strategy,
        )

        failures: list[dict[str, object]] = []
        idx = 0
        for ds_name in datasets:
            idx = self._run_dataset(ds_name, cache, idx, total, failures)

        df = self._write_summary(failures)
        logger.success("Done: {} runs requested, {} failed; {}", total, len(failures), cache)
        if df is not None:
            _print_summary(df)


def _print_summary(df: pd.DataFrame) -> None:
    """Print the main columns of the summary table."""
    cols = [
        c
        for c in [
            "dataset",
            "pattern",
            "model",
            "strategy",
            "n_windows",
            "n_features",
            "accuracy_mean",
            "f1_macro_mean",
            "fit_seconds",
            "error",
        ]
        if c in df.columns
    ]
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    CliApp.run(BasicBaselines)
