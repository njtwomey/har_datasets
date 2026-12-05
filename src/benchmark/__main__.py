"""Benchmark command line: ``python -m benchmark --help``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, CliApp, CliSubCommand, SettingsConfigDict

from benchmark.runner import run_suite
from benchmark.suites import SUITES
from har_datasets.core.config import LogLevel, results_dir
from har_datasets.logging import enable_logging, logger


class RunCommand(BaseModel):
    """Run a predefined suite, optionally restricted to some datasets / models / strategies."""

    suite: str = Field("smoke", description=f"One of {sorted(SUITES)}")
    datasets: list[str] | None = Field(None, description="Restrict to these datasets")
    models: list[str] | None = Field(None, description="Restrict / override models")
    strategies: list[str] | None = Field(None, description="Override strategies")
    out: Path = Field(default_factory=lambda: results_dir("benchmark"), description="Results root directory")
    rerun: bool = Field(False, description="Recompute experiments that already have results")
    n_jobs: int = Field(1, description="Folds evaluated in parallel")

    def cli_cmd(self) -> None:
        """Run the command."""
        suite = SUITES[self.suite]
        update: dict[str, object] = {"n_jobs": self.n_jobs}
        if self.datasets:
            update["datasets"] = self.datasets
        if self.models:
            update["models"] = self.models
        if self.strategies:
            update["strategies"] = self.strategies
        summary = run_suite(suite.model_copy(update=update), self.out, skip_existing=not self.rerun)
        cols = [c for c in ["dataset", "model", "strategy", "f1_macro_mean", "accuracy_mean", "error"] if c in summary]
        print(summary[cols].round(3).to_string(index=False))


class ReportCommand(BaseModel):
    """Print / write a Markdown table of every suite's results."""

    out: Path = Field(default_factory=lambda: results_dir("benchmark"), description="Results root directory")
    metric: str = Field("f1_macro", description="Metric shown in the table")
    markdown: Path | None = Field(None, description="Also write the table to this Markdown file")

    def cli_cmd(self) -> None:
        """Run the command."""
        frames = [pd.read_csv(p).assign(suite=p.parent.name) for p in sorted(self.out.glob("*/summary.csv"))]
        if not frames:
            logger.warning("No results under {}", self.out)
            return
        df = pd.concat(frames, ignore_index=True)
        table = markdown_table(df, self.metric)
        print(table)
        if self.markdown:
            self.markdown.parent.mkdir(parents=True, exist_ok=True)
            self.markdown.write_text(f"{self.metric}: mean ± std across folds.\n\n{table}\n")
            logger.success("Wrote {}", self.markdown)


def markdown_table(df: pd.DataFrame, metric: str) -> str:
    """Datasets as rows, ``model (strategy)`` as columns, cells ``mean ± std`` of ``metric``; best per row in bold."""
    df = df.dropna(subset=[f"{metric}_mean"]).assign(column=lambda d: d["model"] + " (" + d["strategy"] + ")")
    mean = df.pivot_table(index="dataset", columns="column", values=f"{metric}_mean")
    std = df.pivot_table(index="dataset", columns="column", values=f"{metric}_std").reindex_like(mean)
    m, s = mean.to_numpy(dtype=float), std.to_numpy(dtype=float)
    lines = ["| dataset | " + " | ".join(map(str, mean.columns)) + " |", "|---|" + "---|" * len(mean.columns)]
    for i, dataset in enumerate(map(str, mean.index)):
        best = np.nanmax(m[i])
        cells = [
            ""
            if np.isnan(m[i, j])
            else (f"**{m[i, j]:.3f} ± {s[i, j]:.3f}**" if m[i, j] == best else f"{m[i, j]:.3f} ± {s[i, j]:.3f}")
            for j in range(m.shape[1])
        ]
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


class Benchmark(BaseSettings):
    """Run and report har_datasets benchmarks."""

    model_config = SettingsConfigDict(
        cli_prog_name="python -m benchmark", cli_kebab_case=True, cli_implicit_flags=True, env_prefix="HAR_",
        env_file=".env", extra="ignore",
    )  # fmt: skip

    log_level: LogLevel = Field("INFO", description="Log level")
    run: CliSubCommand[RunCommand]
    report: CliSubCommand[ReportCommand]

    def cli_cmd(self) -> None:
        """Dispatch to the chosen subcommand."""
        enable_logging(self.log_level)
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(Benchmark)
