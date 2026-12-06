"""``har bench``: run suites, report their results and list what there is to run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import CliApp, CliPositionalArg, CliSubCommand

from har_datasets.benchmark.config import Suite
from har_datasets.benchmark.report import format_summary, markdown_report, suite_report
from har_datasets.benchmark.runner import SUMMARY_FILE, collect_summary, run_suite
from har_datasets.benchmark.suites import FLOWS, MODELS, SUITES, benchmark_flow, get_suite
from har_datasets.core import Cache, results_dir
from har_datasets.datasets.registry import get_builder, list_datasets
from har_datasets.flows import FLOWS as NAMED_FLOWS
from har_datasets.logging import logger
from har_datasets.models import BASELINES, Component


def _default_out() -> Path:
    return results_dir("benchmark")


def _refuse_unknown(kind: str, names: list[str], available: list[str]) -> None:
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise SystemExit(f"Unknown {kind} {unknown}; available: {sorted(available)}")


class RunCommand(BaseModel):
    """Run a suite (see ``har bench list``), or part of it; experiments already done are skipped."""

    suite: str = Field("smoke", description=f"The suite: one of {sorted(SUITES)}")
    datasets: list[str] | None = Field(None, description="Only these datasets")
    flows: list[str] | None = Field(None, description="Compare these named flows instead (see har bench list)")
    models: list[str] | None = Field(None, description="These models instead (baseline or benchmark model names)")
    strategies: list[str] | None = Field(None, description="These strategies instead (loso, kfold-5, ...)")
    features: str | None = Field(None, description="Compute this feature preset for every model")
    only_prepared: bool = Field(False, description="Skip datasets that are not prepared locally (no downloads)")
    out: Path = Field(default_factory=_default_out, description="Results root directory")
    rerun: bool = Field(False, description="Recompute experiments that already have results")
    n_jobs: int = Field(1, description="Folds evaluated in parallel")
    cache: Literal["windows", "all", "none"] = Field("windows", description="What the cache keeps on disk")

    def suite_to_run(self) -> Suite:
        """The chosen suite with the options applied (unknown names are refused before anything runs)."""
        try:
            suite = get_suite(self.suite)
        except KeyError as exc:
            raise SystemExit(str(exc.args[0])) from None
        update: dict[str, object] = {"n_jobs": self.n_jobs}
        if self.datasets:
            _refuse_unknown("datasets", self.datasets, list_datasets())
            update["datasets"] = self.datasets
        if self.flows:
            _refuse_unknown("flows", self.flows, [*FLOWS, *NAMED_FLOWS])
            update["flows"] = {name: benchmark_flow(name) for name in self.flows}
        if self.models:
            _refuse_unknown("models", self.models, [*BASELINES, *MODELS])
            update["models"] = [MODELS.get(name, name) for name in self.models]
        if self.strategies:
            update["strategies"] = self.strategies
        if self.features:
            update["features"] = self.features
        if self.only_prepared:
            datasets = self.datasets or suite.datasets
            ready = [d for d in datasets if get_builder(d).is_prepared()]
            if skipped := [d for d in datasets if d not in ready]:
                logger.warning("Skipping datasets that are not prepared: {}", skipped)
            if not ready:
                raise SystemExit("None of the suite's datasets is prepared (har prepare <name> prepares one)")
            update["datasets"] = ready
        return suite.model_copy(update=update)

    def cli_cmd(self) -> None:
        """Run the command."""
        suite = self.suite_to_run()
        summary = run_suite(suite, self.out, skip_existing=not self.rerun, cache=Cache(persist=self.cache))
        print(format_summary(summary))  # every experiment of the suite saved so far


def _saved_suite(directory: Path) -> Suite | None:
    """The suite definition saved with its results, if this version can read it."""
    path = directory / "suite.json"
    try:
        return Suite.model_validate_json(path.read_text()) if path.exists() else None
    except ValidationError:
        return None


class ReportCommand(BaseModel):
    """Print a Markdown table of each suite's results (all suites with results, or those named)."""

    suites: CliPositionalArg[list[str]] = Field(default_factory=list, description="Suites (default: every one run)")
    out: Path = Field(default_factory=_default_out, description="Results root directory")
    metric: str = Field("f1_macro", description="Metric shown in the tables")
    markdown: Path | None = Field(None, description="Also write the full report (with details) to this file")

    def cli_cmd(self) -> None:
        """Run the command."""
        directories = sorted(p.parent for p in self.out.glob(f"*/{SUMMARY_FILE}"))
        if self.suites:
            directories = [self.out / name for name in self.suites]
        summaries = {d.name: collect_summary(d) for d in directories}
        summaries = {name: df for name, df in summaries.items() if not df.empty}
        if not summaries:
            raise SystemExit(f"No benchmark results under {self.out}: run a suite first (har bench run)")
        suites = {name: _saved_suite(self.out / name) for name in summaries}
        for name, df in summaries.items():
            print(suite_report(name, df, self.metric, suites[name], details=False))
        if self.markdown:
            self.markdown.parent.mkdir(parents=True, exist_ok=True)
            self.markdown.write_text(markdown_report(summaries, self.metric, suites))
            logger.success("Wrote {}", self.markdown)


def _describe(model: str | Component) -> str:
    return model if isinstance(model, str) else model.label


class ListCommand(BaseModel):
    """List the suites, and the flows and models a run can choose from."""

    def cli_cmd(self) -> None:
        """Run the command."""
        for suite in SUITES.values():
            n = len(suite.experiments())
            print(f"{suite.name}: {n} experiments. {suite.description}")
            print(f"    datasets:   {', '.join(suite.datasets)}")
            if suite.flows:
                print(f"    flows:      {', '.join(suite.flows)}")
            print(f"    models:     {', '.join(_describe(m) for m in suite.models)}")
            print(f"    strategies: {', '.join(suite.strategies)}")
        print("\nflows (--flows):")
        for name, flow in {**NAMED_FLOWS, **FLOWS}.items():
            print(f"    {name:<22} {flow.description}")
        print("\nmodels (--models):")
        for name in [*BASELINES, *MODELS]:
            component = MODELS.get(name) or BASELINES[name]
            print(f"    {name:<22} {json.dumps(component.model_dump(mode='json', exclude={'name'}))[:90]}")


class BenchCommand(BaseModel):
    """Run benchmark suites and report their results."""

    run: CliSubCommand[RunCommand] = Field(description="Run a suite, skipping experiments already done")
    report: CliSubCommand[ReportCommand] = Field(description="Print or write a Markdown report of the results")
    list: CliSubCommand[ListCommand] = Field(description="List the suites, flows and models")

    def cli_cmd(self) -> None:
        """Dispatch to the chosen subcommand."""
        CliApp.run_subcommand(self)
