"""The ``har`` command-line tool (pydantic-settings CLI).

Examples::

    har datasets                 # list datasets and whether they are prepared locally
    har info pamap2              # full metadata as JSON
    har prepare usc_had pamap2   # download + convert (all datasets if none given)
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, CliApp, CliPositionalArg, CliSubCommand, SettingsConfigDict

from har_datasets.core.config import LogLevel
from har_datasets.datasets.registry import get_builder, get_info, list_datasets
from har_datasets.logging import enable_logging, logger


class DatasetsCommand(BaseModel):
    """List available datasets (``*`` marks those prepared locally)."""

    def cli_cmd(self) -> None:
        """Run the command."""
        for name in list_datasets():
            builder = get_builder(name)
            i = builder.info
            mark = "*" if builder.is_prepared() else " "
            print(
                f"{mark} {name:<12} {i.year}  {i.n_subjects:>3} subj  {i.fs:>5g} Hz  "
                f"{len(i.activities):>2} activities  {', '.join(i.placements)}"
            )


class InfoCommand(BaseModel):
    """Print a dataset's metadata as JSON."""

    name: CliPositionalArg[str] = Field(description="Dataset name")

    def cli_cmd(self) -> None:
        """Run the command."""
        print(json.dumps(get_info(self.name).model_dump(mode="json"), indent=2))


class PrepareCommand(BaseModel):
    """Download and convert datasets to the standard format."""

    names: CliPositionalArg[list[str]] = Field(default_factory=list, description="Datasets (default: all)")
    force: bool = Field(False, description="Rebuild even if a processed copy exists")

    def cli_cmd(self) -> None:
        """Run the command."""
        for name in self.names or list_datasets():
            ds = get_builder(name).prepare(force=self.force)
            logger.success("{}", ds)


class Har(BaseSettings):
    """Standardised wearable human activity recognition datasets."""

    model_config = SettingsConfigDict(
        cli_prog_name="har", cli_kebab_case=True, cli_implicit_flags=True, env_prefix="HAR_", env_file=".env",
        extra="ignore",
    )  # fmt: skip

    log_level: LogLevel = Field("INFO", description="Log level")
    datasets: CliSubCommand[DatasetsCommand]
    info: CliSubCommand[InfoCommand]
    prepare: CliSubCommand[PrepareCommand]

    def cli_cmd(self) -> None:
        """Dispatch to the chosen subcommand."""
        enable_logging(self.log_level)
        CliApp.run_subcommand(self)


def app() -> None:
    """Console-script entry point."""
    CliApp.run(Har)


if __name__ == "__main__":  # pragma: no cover
    app()
