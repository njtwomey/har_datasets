"""Compute or verify the sha256 checksums pinned in each dataset's ``RemoteFile`` entries.

Usage: ``uv run scripts/checksums.py [--names '["pamap2"]']`` (uses already-downloaded archives).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from har_datasets.datasets.registry import get_builder, list_datasets
from har_datasets.logging import enable_logging, logger


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class Checksums(BaseSettings):
    """Compare local archives with the pinned checksums."""

    model_config = SettingsConfigDict(cli_parse_args=True, cli_kebab_case=True)

    names: list[str] = Field(default_factory=list, description="Datasets to check (default: all)")

    def cli_cmd(self) -> None:
        """Check every file and report mismatches."""
        enable_logging()
        bad = 0
        for name in self.names or list_datasets():
            builder = get_builder(name)
            for f in builder.info.files:
                path = builder.raw_dir / f.filename
                if not path.exists():
                    logger.warning("{}: {} not downloaded", name, f.filename)
                    continue
                digest = sha256(path)
                if digest == f.sha256:
                    logger.success("{}: {} ok", name, f.filename)
                else:
                    bad += 1
                    logger.error("{}: {} pinned={} actual={}", name, f.filename, f.sha256, digest)
        if bad:
            raise SystemExit(f"{bad} checksum mismatch(es)")


if __name__ == "__main__":
    CliApp.run(Checksums)
