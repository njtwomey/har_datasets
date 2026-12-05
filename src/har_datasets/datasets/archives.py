"""Archive extraction helpers."""

from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path

from har_datasets.logging import logger


def is_archive(p: Path) -> bool:
    """Whether ``p`` is a zip or tar archive."""
    return zipfile.is_zipfile(p) or tarfile.is_tarfile(p)


def extract(p: Path, dest: Path) -> None:
    """Extract archive ``p`` into ``dest`` (tar members are filtered for safety)."""
    logger.debug("Extracting {} -> {}", p.name, dest)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            z.extractall(dest)
    else:
        with tarfile.open(p) as t:
            t.extractall(dest, filter="data")


def extract_nested(root: Path) -> None:
    """Archives inside archives are common (e.g. UCI wraps zips in zips). Extract them in place."""
    while True:
        nested = [p for p in root.rglob("*") if p.is_file() and p.suffix in {".zip", ".tar", ".gz", ".tgz"}]
        nested = [p for p in nested if is_archive(p) and not (p.parent / (p.name + ".extracted")).exists()]
        if not nested:
            return
        for p in nested:
            extract(p, p.parent)
            (p.parent / (p.name + ".extracted")).touch()
