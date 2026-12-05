"""Download and convert datasets (all by default).

Usage: ``uv run scripts/prepare_datasets.py [--names '["pamap2","harth"]'] [--force]``
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from har_datasets.datasets.registry import get_builder, list_datasets
from har_datasets.logging import enable_logging, logger


class PrepareDatasets(BaseSettings):
    """Prepare datasets, continuing past failures and summarising at the end."""

    model_config = SettingsConfigDict(cli_parse_args=True, cli_kebab_case=True, cli_implicit_flags=True)

    names: list[str] = Field(default_factory=list, description="Datasets to prepare (default: all)")
    force: bool = Field(False, description="Rebuild even if a processed copy exists")

    def cli_cmd(self) -> None:
        """Prepare each dataset."""
        enable_logging()
        failed: list[str] = []
        for name in self.names or list_datasets():
            try:
                ds = get_builder(name).prepare(force=self.force)
                logger.success("{}", ds)
            except Exception:
                logger.exception("Failed to prepare {}", name)
                failed.append(name)
        if failed:
            raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    CliApp.run(PrepareDatasets)
