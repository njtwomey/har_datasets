"""The ``har`` command-line tool (pydantic-settings CLI).

Examples::

    har datasets                     # list datasets and whether they are prepared locally
    har info pamap2                  # full metadata as JSON
    har prepare usc_had pamap2       # download + convert (all datasets if none given)
    har prepare --keep-going         # every dataset, carrying on past failures
    har checksums pamap2             # compare downloaded files with their pinned sha256
    har urls                         # check that every dataset's download links still answer
    har bench list                   # benchmark suites, flows and models
    har bench run --suite smoke      # run a benchmark suite (experiments already done are skipped)
    har bench report                 # Markdown tables of the benchmark results
    har clean                        # how much space the cache, downloads, datasets and results take
    har clean --cache --dry-run      # what clearing the cache would delete, and its size
    har clean --cache --raw          # delete the cache and the downloads (prepared datasets stay usable)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from importlib.metadata import version
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, CliApp, CliPositionalArg, CliSubCommand, SettingsConfigDict

from har_datasets.benchmark.cli import BenchCommand
from har_datasets.core.config import LogLevel, cache_dir, data_home, processed_dir, raw_dir, results_dir
from har_datasets.datasets.registry import get_builder, get_info, list_datasets
from har_datasets.logging import enable_logging, logger


def _known(names: list[str]) -> list[str]:
    """``names`` (all datasets if empty), refusing unknown ones before any work starts."""
    available = list_datasets()
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise SystemExit(f"Unknown datasets {unknown}; available: {available}")
    return names or available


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
    keep_going: bool = Field(False, description="Carry on after a dataset fails, and list the failures at the end")

    def cli_cmd(self) -> None:
        """Run the command."""
        names = _known(self.names)
        failed: list[str] = []
        for name in names:
            try:
                ds = get_builder(name).prepare(force=self.force)
            except Exception:
                if not self.keep_going:
                    raise
                logger.exception("Failed to prepare {}", name)
                failed.append(name)
                continue
            logger.success("{}", ds)
        if failed:
            raise SystemExit(f"Failed to prepare {len(failed)} of {len(names)} datasets: {', '.join(failed)}")


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class ChecksumsCommand(BaseModel):
    """Check downloaded files against the sha256 each dataset pins (files not downloaded are skipped)."""

    names: CliPositionalArg[list[str]] = Field(default_factory=list, description="Datasets (default: all)")

    def cli_cmd(self) -> None:
        """Run the command."""
        mismatched: list[str] = []
        checked = 0
        for name in _known(self.names):
            builder = get_builder(name)
            for f in builder.info.files:
                path = builder.raw_dir / f.filename
                if not path.exists():
                    print(f"missing   {name}: {f.filename} (not downloaded)")
                    continue
                digest = _sha256(path)
                checked += 1
                if f.sha256 is None:
                    print(f"unpinned  {name}: {f.filename} sha256={digest}")
                elif digest == f.sha256:
                    print(f"ok        {name}: {f.filename}")
                else:
                    mismatched.append(f"{name}/{f.filename}")
                    print(f"MISMATCH  {name}: {f.filename} pinned={f.sha256} actual={digest}")
        if mismatched:
            raise SystemExit(f"{len(mismatched)} of {checked} files differ from their pinned sha256: {mismatched}")
        print(f"{checked} downloaded files checked, none differ from their pinned sha256")


def answers(url: str, timeout: float = 30.0, *, retries: int = 1, pause: float = 5.0) -> tuple[bool, str]:
    """Whether a download link still answers, and how: its HTTP status, or why it failed.

    A ``HEAD`` request comes first; servers that refuse it get a ``GET`` of the first byte only. A link that
    fails for a reason that may pass (refused or too many requests, a server error, no connection) is tried again.

    Args:
        url: The link.
        timeout: Seconds to wait for each request.
        retries: Further attempts after a failure that may pass.
        pause: Seconds between attempts.

    Returns:
        ``(True, "HTTP 200")`` and the like, or ``(False, reason)``.
    """
    headers = {"User-Agent": f"har-datasets/{version('har-datasets')} (link check)"}
    reason, transient = "", False
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(pause)
        for method, extra in (("HEAD", {}), ("GET", {"Range": "bytes=0-0"})):
            request = urllib.request.Request(url, method=method, headers={**headers, **extra})
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return True, f"HTTP {response.status}"
            except urllib.error.HTTPError as exc:
                reason, transient = f"HTTP {exc.code}", exc.code in (403, 429) or exc.code >= 500
            except (urllib.error.URLError, OSError) as exc:
                reason, transient = str(getattr(exc, "reason", exc)), True
        if not transient:
            break
    return False, reason


class UrlsCommand(BaseModel):
    """Check that every download link (and mirror) of the datasets still answers, without downloading."""

    names: CliPositionalArg[list[str]] = Field(default_factory=list, description="Datasets (default: all)")
    timeout: float = Field(30.0, description="Seconds to wait for each request")
    interval: float = Field(1.0, description="Seconds between two requests to the same server")

    def cli_cmd(self) -> None:
        """Run the command."""
        links = [
            (name, f.filename, url)
            for name in _known(self.names)
            for f in get_builder(name).info.files
            for url in (f.url, *f.mirrors)
        ]
        # servers in parallel, but one request at a time to each, spaced out (some refuse bursts with 403)
        by_host: dict[str, list[int]] = {}
        for i, (_, _, url) in enumerate(links):
            by_host.setdefault(urllib.parse.urlsplit(url).netloc, []).append(i)
        results: dict[int, tuple[bool, str]] = {}

        def check(indices: list[int]) -> None:
            for k, i in enumerate(indices):
                if k:
                    time.sleep(self.interval)
                results[i] = answers(links[i][2], self.timeout)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(check, by_host.values()))
        dead: list[str] = []
        for i, (name, filename, url) in enumerate(links):
            ok, how = results[i]
            print(f"{'ok  ' if ok else 'DEAD'}  {name}: {filename} {url} ({how})")
            if not ok:
                dead.append(url)
        if dead:
            raise SystemExit(f"{len(dead)} of {len(links)} download links do not answer: {dead}")
        print(f"All {len(links)} download links answer")


def _clean_targets() -> dict[str, tuple[str, Path]]:
    """What ``har clean`` can delete: flag -> (what it is, its directory under the configured data home)."""
    return {
        "cache": ("flow, feature and model cache", cache_dir()),
        "raw": ("downloads and extracted files", raw_dir("_").parent),  # the parent of every dataset's raw dir
        "processed": ("prepared datasets", processed_dir("_").parent),
        "results": ("saved evaluations and benchmark results", results_dir()),
    }


def _disk_usage(path: Path) -> int:
    """Bytes in the files under ``path`` (links are not followed, except ``path`` itself)."""
    total = 0
    for root, _, files in path.walk():
        for name in files:
            with suppress(OSError):
                total += (root / name).lstat().st_size
    return total


def _empty(path: Path) -> None:
    """Delete everything in ``path``, keeping the directory itself (it may be a link to another disk)."""
    if not path.is_dir():
        return
    for child in path.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


class CleanCommand(BaseModel):
    """Delete the cache, downloads, prepared datasets or results under the data home (or, by default, show sizes)."""

    cache: bool = Field(False, description="The flow, feature and model cache (recomputed when needed)")
    raw: bool = Field(False, description="Downloads and extracted files (prepared datasets stay usable)")
    processed: bool = Field(False, description="Prepared datasets (downloaded and converted again on next use)")
    results: bool = Field(False, description="Saved evaluations and benchmark results")
    all: bool = Field(False, description="All of the above")
    dry_run: bool = Field(False, description="Only show what would be deleted, and its size")

    def cli_cmd(self) -> None:
        """Run the command."""
        targets = _clean_targets()
        chosen = [key for key in targets if self.all or getattr(self, key)]
        print(f"Data home: {data_home().absolute()}")
        if not chosen:
            for key, (what, path) in targets.items():
                print(f"  --{key:<10} {_human(_disk_usage(path)):>9}  {what} ({path})")
            print("Nothing deleted: choose with the flags above or --all (add --dry-run to preview).")
            return
        freed = 0
        for key in chosen:
            what, path = targets[key]
            size = _disk_usage(path)
            freed += size
            if not self.dry_run:
                _empty(path)
            print(f"  {'would delete' if self.dry_run else 'deleted'} {what}: {path} ({_human(size)})")
        print(f"{'Would free' if self.dry_run else 'Freed'} {_human(freed)}")


class Har(BaseSettings):
    """Standardised wearable human activity recognition datasets."""

    model_config = SettingsConfigDict(
        cli_prog_name="har", cli_kebab_case=True, cli_implicit_flags=True, env_prefix="HAR_", env_file=".env",
        extra="ignore",
    )  # fmt: skip

    log_level: LogLevel = Field("INFO", description="Log level")
    datasets: CliSubCommand[DatasetsCommand] = Field(description="List datasets (* marks those prepared locally)")
    info: CliSubCommand[InfoCommand] = Field(description="Print a dataset's metadata as JSON")
    prepare: CliSubCommand[PrepareCommand] = Field(description="Download and convert datasets")
    checksums: CliSubCommand[ChecksumsCommand] = Field(description="Check downloaded files against their sha256")
    urls: CliSubCommand[UrlsCommand] = Field(description="Check that every download link still answers")
    bench: CliSubCommand[BenchCommand] = Field(description="Run benchmark suites and report their results")
    clean: CliSubCommand[CleanCommand] = Field(description="Free space: delete caches, downloads, datasets or results")

    def cli_cmd(self) -> None:
        """Dispatch to the chosen subcommand."""
        enable_logging(self.log_level)
        CliApp.run_subcommand(self)


def app() -> None:
    """Console-script entry point."""
    CliApp.run(Har)


if __name__ == "__main__":  # pragma: no cover
    app()
