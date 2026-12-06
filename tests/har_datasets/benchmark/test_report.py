from __future__ import annotations

import numpy as np
import pandas as pd

from har_datasets.benchmark import Suite, markdown_report, markdown_table
from har_datasets.benchmark.report import details_table, format_summary, suite_report
from har_datasets.flows import Flow, Resample, Window

NAN = float("nan")


def _summary(**extra):
    return pd.DataFrame({
        "id": ["a1", "a2", "b1", "b2"],
        "dataset": ["a", "a", "b", "b"],
        "model": ["m1", "m2", "m1", "m2"],
        "strategy": ["loso"] * 4,
        "f1_macro_mean": [0.4, 0.7, 0.9, NAN],  # a failed experiment has no score
        "f1_macro_std": [0.1, 0.05, 0.0, NAN],
        **extra,
    })  # fmt: skip


def test_markdown_table():
    assert markdown_table(_summary(), "f1_macro").splitlines() == [
        "| dataset | m1 (loso) | m2 (loso) |",
        "|---|---:|---:|",
        "| a | 0.400 ± 0.100 | **0.700 ± 0.050** |",
        "| b | **0.900 ± 0.000** |  |",
        "| *mean over datasets* | 0.650 | **0.700** |",  # over the datasets each column has
    ]
    assert markdown_table(_summary(), "f1_macro", mean_row=False).splitlines()[-1].startswith("| b |")
    assert markdown_table(_summary(), "accuracy") == "No accuracy scores."


def _full():
    df = _summary(flow=["fast", "slow", "fast", "slow"], error=[None, None, None, "ValueError('boom')"],
                  evaluated_as=["loso"] * 4, n_subjects=[4, 4, 3, 3], n_classes=[3, 3, 2, 2],
                  n_windows=[1000, 1000, 120, 120], n_folds=[4, 4, 3, 3], fit_seconds=[1.0, 2.0, 0.5, NAN],
                  accuracy_mean=[0.6, 0.8, 0.95, NAN], accuracy_std=[0.1, 0.1, 0.0, NAN])  # fmt: skip
    return df.assign(strategy=["loso", "loso", "kfold-5", "kfold-5"])


def test_suite_report_has_a_table_per_flow_details_and_failures():
    flow = Flow(description="Fast flow.", steps=[Resample(fs=50)], window=Window())
    suite = Suite(name="s", description="What s measures.", datasets=["a", "b"], models=["m1", "m2"],
                  flows={"fast": flow, "slow": flow})  # fmt: skip
    text = suite_report("s", _full(), "f1_macro", suite)
    assert text.startswith("## s\n\nWhat s measures.")
    assert "### fast\n\nFast flow.\n\n| dataset | m1 (loso) | m1 (kfold-5) |" in text
    assert "### slow" in text
    assert "| b | slow | m2 |" not in text  # failed: no detail row ...
    assert "| b2 | `ValueError('boom')` |" in text  # ... but listed as failed
    assert "| a | fast | m1 | loso | 4 | 3 | 1,000 | 4 | 0.600 ± 0.100 |" in text
    short = suite_report("s", _full(), "f1_macro", suite, details=False)
    assert "### Details" not in short and "### Failed" not in short


def test_details_mark_a_strategy_run_as_another():
    df = _full().assign(evaluated_as=["loso", "loso", "loso", "loso"])
    assert "| b | fast | m1 | kfold-5 (as loso) |" in details_table(df)


def test_markdown_report_and_terminal_summary():
    text = markdown_report({"one": _summary(), "two": _full()}, "f1_macro")
    assert text.startswith("# Benchmark results")
    assert "## one" in text and "## two" in text
    printed = format_summary(_full())
    assert "flow" in printed.splitlines()[0] and "boom" in printed
    assert "flow" not in format_summary(_summary(flow=[None] * 4)).splitlines()[0]
    assert np.isnan(_summary()["f1_macro_mean"].iloc[3])
