"""Archive extraction helpers."""

from __future__ import annotations

import tarfile
import zipfile
from collections.abc import Collection
from pathlib import Path

from har_datasets.logging import logger

#: file name suffixes of the archives :func:`extract_nested` looks inside
_NESTED_SUFFIXES = frozenset({".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz"})


def is_archive(p: Path) -> bool:
    """Whether ``p`` is a zip or tar archive."""
    return zipfile.is_zipfile(p) or tarfile.is_tarfile(p)


def extract(p: Path, dest: Path) -> None:
    """Extract archive ``p`` into ``dest``.

    Members cannot land outside ``dest``: zip extraction strips ``..`` and leading ``/`` from member names, and
    tar members pass the ``"data"`` filter, which refuses such paths, links out of ``dest`` and special files.
    """
    logger.debug("Extracting {} -> {}", p.name, dest)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            z.extractall(dest)
    else:
        with tarfile.open(p) as t:
            t.extractall(dest, filter="data")


def extract_nested(root: Path, keep: Collection[Path] = ()) -> None:
    """Extract the archives found under ``root`` next to themselves, and delete them once extracted.

    Archives inside archives are common (UCI, for one, wraps zips in zips), so this repeats until no archive is left.
    An inner archive is a duplicate of what it holds, and can be extracted again from the download it came from, so
    deleting it loses nothing. A file that is one of ``keep`` (a download hard-linked into ``root``) is extracted
    but never deleted.

    Args:
        root: The directory to search, recursively.
        keep: Files never to delete (the pinned downloads).
    """
    kept = [k for k in keep if k.exists()]
    done: set[Path] = set()
    while True:
        nested = sorted(
            p for p in root.rglob("*") if p.suffix.lower() in _NESTED_SUFFIXES and p.is_file() and p not in done
        )
        nested = [p for p in nested if is_archive(p)]
        if not nested:
            return
        for p in nested:
            extract(p, p.parent)
            if any(p.samefile(k) for k in kept):
                done.add(p)
            else:
                p.unlink()
