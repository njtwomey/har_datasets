from __future__ import annotations

import json

import pytest
from pydantic_settings import CliApp

from har_datasets.benchmark.cli import RunCommand
from har_datasets.cli import Har


def _bench(*args: str) -> None:
    CliApp.run(Har, cli_args=["bench", *args])


def test_run_and_report(home, dataset, tmp_path, capsys):
    out = tmp_path / "bench"
    _bench("run", "--suite", "smoke", "--datasets", '["synthetic"]', "--models", '["logreg_ecdf"]', "--strategies",
           '["kfold-2"]', "--out", str(out))  # fmt: skip
    printed = capsys.readouterr().out
    assert "synthetic" in printed and "logreg_ecdf" in printed
    markdown = tmp_path / "docs" / "benchmarks.md"
    _bench("report", "--out", str(out), "--markdown", str(markdown))
    printed = capsys.readouterr().out
    assert "## smoke" in printed and "| synthetic | **" in printed and "### Details" not in printed
    text = markdown.read_text()
    assert text.startswith("# Benchmark results") and "### Details" in text
    assert json.loads((out / "smoke" / "suite.json").read_text())["datasets"] == ["synthetic"]


def test_run_with_flows_and_benchmark_models(home, dataset, tmp_path, capsys):
    out = tmp_path / "bench"
    _bench("run", "--suite", "linear", "--datasets", '["synthetic"]', "--flows", '["acc_only","acc_magnitude"]',
           "--models", '["logreg"]', "--features", "statistical", "--strategies", '["kfold-2"]', "--out", str(out),
           "--cache", "none")  # fmt: skip
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:4] == ["dataset", "flow", "model", "strategy"]
    assert [line.split()[1] for line in lines[1:]] == ["acc_magnitude", "acc_only"]
    assert not (home / "cache" / "flows").exists()  # --cache none: nothing written


def test_run_refuses_unknown_names_before_starting(tmp_path):
    for option, value in [("--suite", "nope"), ("--datasets", '["nope"]'), ("--flows", '["nope"]'),
                          ("--models", '["nope"]')]:  # fmt: skip
        with pytest.raises(SystemExit, match="nope"):
            _bench("run", option, value, "--out", str(tmp_path))
    assert not any(tmp_path.iterdir())


def test_only_prepared_skips_the_others(home, dataset):
    suite = RunCommand(suite="smoke", datasets=["synthetic", "usc_had"], only_prepared=True).suite_to_run()
    assert suite.datasets == ["synthetic"]
    with pytest.raises(SystemExit, match="None of the suite's datasets is prepared"):
        RunCommand(suite="smoke", only_prepared=True).suite_to_run()


def test_report_without_results_says_so(tmp_path):
    with pytest.raises(SystemExit, match="No benchmark results under"):
        _bench("report", "--out", str(tmp_path))


def test_list(capsys):
    _bench("list")
    out = capsys.readouterr().out
    assert "smoke: 1 experiments." in out
    assert "linear:" in out and "flows:      acc_only, acc_magnitude, acc_gyro" in out
    assert "acc_gyro" in out.split("flows (--flows):")[1]
    assert "logreg_balanced" in out.split("models (--models):")[1]
