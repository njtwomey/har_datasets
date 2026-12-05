"""Benchmark suite for har_datasets.

An :class:`~benchmark.config.Experiment` is plain data (dataset + flow + model + strategy). The runner
executes experiments, memoises the windowed data on disk, and writes tidy results::

    uv run python -m benchmark run --suite smoke
    uv run python -m benchmark run --suite standard --datasets '["uci_har","pamap2"]'
    uv run python -m benchmark report
"""

from benchmark.config import Experiment, Suite
from benchmark.runner import run_experiment, run_suite

__all__ = ["Experiment", "Suite", "run_experiment", "run_suite"]
