"""Markdown tables and reports of saved benchmark results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np
import pandas as pd

import har_datasets
from har_datasets.benchmark.config import Suite

#: the columns of the detail table: (summary column, heading)
_DETAILS = [
    ("n_subjects", "subjects"), ("n_classes", "classes"), ("n_windows", "windows"), ("n_folds", "folds"),
    ("accuracy", "accuracy"), ("balanced_accuracy", "balanced accuracy"), ("f1_macro", "F1 macro"),
    ("auroc_macro", "AUROC macro"), ("fit_seconds", "fit (s)"),
]  # fmt: skip


def _column(df: pd.DataFrame) -> pd.Series:
    """``model (strategy)`` for each row: the configuration a table column stands for."""
    return df["model"].astype(str) + " (" + df["strategy"].astype(str) + ")"


def _cell(mean: float, std: float, *, bold: bool = False) -> str:
    if np.isnan(mean):
        return ""
    text = f"{mean:.3f}" if np.isnan(std) else f"{mean:.3f} ± {std:.3f}"
    return f"**{text}**" if bold else text


def markdown_table(df: pd.DataFrame, metric: str, *, mean_row: bool = True) -> str:
    """Datasets as rows, ``model (strategy)`` as columns, cells ``mean ± std`` of ``metric`` over folds.

    The best cell of each row is in bold. Failed experiments (no score) leave their cell empty.

    Args:
        df: Summary rows (``dataset``, ``model``, ``strategy``, ``<metric>_mean`` and ``<metric>_std`` columns).
        metric: The metric, e.g. ``f1_macro``.
        mean_row: End with the mean over datasets of each column (over the datasets it has a score for).

    Returns:
        The table.
    """
    mean_col, std_col = f"{metric}_mean", f"{metric}_std"
    if mean_col not in df:
        return f"No {metric} scores."
    df = df.dropna(subset=[mean_col]).assign(column=_column)
    if df.empty:
        return f"No {metric} scores."
    columns = list(dict.fromkeys(df["column"]))  # in the order of the rows
    mean = df.pivot_table(index="dataset", columns="column", values=mean_col)[columns]
    std = df.pivot_table(index="dataset", columns="column", values=std_col, dropna=False).reindex_like(mean)
    m, s = mean.to_numpy(dtype=float), std.to_numpy(dtype=float)
    lines = ["| dataset | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for i, dataset in enumerate(map(str, mean.index)):
        best = np.nanmax(m[i])
        cells = [_cell(m[i, j], s[i, j], bold=m[i, j] == best) for j in range(len(columns))]
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    if mean_row and len(mean.index) > 1:
        overall = np.nanmean(m, axis=0)
        best = np.nanmax(overall)
        cells = [_cell(v, float("nan"), bold=v == best) for v in overall]
        lines.append("| *mean over datasets* | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _number(value: object, decimals: int) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if decimals == 0:
        return f"{int(float(str(value))):,}"
    return f"{float(str(value)):.{decimals}f}"


def details_table(df: pd.DataFrame) -> str:
    """One row per experiment that has results: its data (subjects, classes, windows, folds) and main scores."""
    ok = df[df["accuracy_mean"].notna()] if "accuracy_mean" in df else df.iloc[0:0]
    flows = "flow" in ok and ok["flow"].notna().any()
    head = ["dataset", *(["flow"] if flows else []), "model", "strategy", *(h for _, h in _DETAILS)]
    lines = ["| " + " | ".join(head) + " |", "|---|" + ("---|" if flows else "") + "---|---|" + "---:|" * len(_DETAILS)]
    for r in ok.to_dict(orient="records"):
        cells = [str(r["dataset"]), *([str(r.get("flow") or "")] if flows else []), str(r["model"])]
        strategy = str(r["strategy"])
        if isinstance(r.get("evaluated_as"), str) and r["evaluated_as"] != strategy:
            strategy = f"{strategy} (as {r['evaluated_as']})"
        cells.append(strategy)
        for key, _ in _DETAILS:
            if key in ("n_subjects", "n_classes", "n_windows", "n_folds"):
                cells.append(_number(r.get(key), 0))
            elif key == "fit_seconds":
                cells.append(_number(r.get(key), 1))
            else:
                cells.append(_cell(float(r.get(f"{key}_mean", np.nan)), float(r.get(f"{key}_std", np.nan))))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def suite_report(name: str, df: pd.DataFrame, metric: str, suite: Suite | None = None, *, details: bool = True) -> str:
    """The Markdown section of one suite: what it runs, the ``metric`` table (one per flow), details and failures.

    Args:
        name: Suite name.
        df: Its summary (see :func:`~har_datasets.benchmark.collect_summary`).
        metric: The metric of the main tables.
        suite: The suite's definition (from its ``suite.json``), for its description and flows.
        details: Also list every experiment's data and main scores, and the failed experiments.

    Returns:
        The section, starting with a level-2 heading.
    """
    lines = [f"## {name}", ""]
    if suite is not None and suite.description:
        lines += [suite.description, ""]
    lines += [f"{metric}: mean ± std over subject-wise folds; the best per dataset in bold.", ""]
    flows = [f for f in dict.fromkeys(df["flow"]) if isinstance(f, str)] if "flow" in df else []
    if flows:
        for flow in flows:
            described = suite.flows.get(flow) if suite is not None else None
            lines += [f"### {flow}", ""]
            if described is not None and described.description:
                lines += [described.description, ""]
            lines += [markdown_table(df[df["flow"] == flow], metric), ""]
    else:
        lines += [markdown_table(df, metric), ""]
    if not details:
        return "\n".join(lines)
    lines += ["### Details", "", details_table(df), ""]
    if "error" in df and df["error"].notna().any():
        failed = df[df["error"].notna()]
        lines += ["### Failed", "", "| experiment | error |", "|---|---|"]
        lines += [f"| {r.id} | `{str(r.error).replace('|', '/')}` |" for r in failed.itertuples()]
        lines.append("")
    return "\n".join(lines)


def markdown_report(
    summaries: Mapping[str, pd.DataFrame], metric: str = "f1_macro", suites: Mapping[str, Suite | None] | None = None
) -> str:
    """A Markdown report of several suites' results (see :func:`suite_report`).

    Args:
        summaries: Suite name -> its summary table.
        metric: The metric of the main tables.
        suites: Suite name -> its definition, where known.

    Returns:
        The report.
    """
    generated = datetime.now(UTC).strftime("%Y-%m-%d")
    made = f"Made by `har bench report` on {generated} with har-datasets {har_datasets.__version__}."
    lines = ["# Benchmark results", "", made, ""]
    for name, df in summaries.items():
        lines.append(suite_report(name, df, metric, (suites or {}).get(name)))
    return "\n".join(lines)


def format_summary(df: pd.DataFrame, columns: Sequence[str] = ("f1_macro_mean", "accuracy_mean")) -> str:
    """The main columns of a summary as plain text, for the terminal."""
    keep = [c for c in ["dataset", "flow", "model", "strategy", *columns, "error"] if c in df]
    if "flow" in keep and df["flow"].isna().all():
        keep.remove("flow")
    return df[keep].round(3).to_string(index=False)
