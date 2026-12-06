"""Benchmark suites: grids of experiments run, saved and reported in one go (the ``har bench`` command).

An :class:`Experiment` is plain data (dataset, flow, model, strategy). A :class:`Suite` is a grid of them. Running
a suite saves every experiment's results in its own folder and skips those already done::

    har bench list                                     # the suites, flows and models
    har bench run --suite smoke
    har bench run --suite linear --only-prepared --datasets '["uci_har","pamap2"]'
    har bench report --markdown docs/benchmarks.md

The same from Python::

    from har_datasets.benchmark import SUITES, run_suite

    summary = run_suite(SUITES["smoke"])
"""

from har_datasets.benchmark.config import Experiment, Suite
from har_datasets.benchmark.report import markdown_report, markdown_table
from har_datasets.benchmark.runner import collect_summary, experiment_windows, run_experiment, run_suite
from har_datasets.benchmark.suites import FLOWS, MODELS, SUITES, benchmark_flow, get_suite

__all__ = [
    "FLOWS",
    "MODELS",
    "SUITES",
    "Experiment",
    "Suite",
    "benchmark_flow",
    "collect_summary",
    "experiment_windows",
    "get_suite",
    "markdown_report",
    "markdown_table",
    "run_experiment",
    "run_suite",
]
