"""Safe file writes: every file and directory the package stores appears whole or not at all.

Writers put their output in a uniquely named temporary file (or directory) next to the target and move it into place
with a single rename, so a reader never sees half a file, two processes writing the same cache entry do not trample
each other, and an interrupted write leaves the previous version (or nothing) behind. The cache, ``HARDataset.save``,
``Windows.save`` and ``save_model`` all write through these helpers.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO


def _temporary(path: Path) -> Path:
    """A unique name for a temporary file or directory next to ``path`` (hidden, so listings skip it)."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def _fsync_dir(directory: Path) -> None:
    """Flush a directory's entries to disk (where the platform allows it)."""
    with contextlib.suppress(OSError):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextlib.contextmanager
def atomic_write(path: str | Path) -> Iterator[BinaryIO]:
    """Write a file in one piece: yield a binary file to write, then move it to ``path`` (replacing what is there).

    The data goes to a unique temporary file in the same directory, which is flushed to disk and renamed onto
    ``path`` when the block ends without an error; on an error it is deleted and ``path`` is left as it was.

    Example:
        >>> import tempfile
        >>> target = Path(tempfile.mkdtemp()) / "hello.txt"
        >>> with atomic_write(target) as f:
        ...     _ = f.write(b"hello")
        >>> target.read_text()
        'hello'
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temporary(path)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)  # the umask applies, as for any new file
    try:
        with os.fdopen(fd, "wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


def write_bytes(path: str | Path, data: bytes) -> Path:
    """Write ``data`` to ``path`` atomically (see :func:`atomic_write`)."""
    with atomic_write(path) as f:
        f.write(data)
    return Path(path)


def write_text(path: str | Path, text: str) -> Path:
    """Write UTF-8 ``text`` to ``path`` atomically (see :func:`atomic_write`)."""
    return write_bytes(path, text.encode())


@contextlib.contextmanager
def atomic_directory(path: str | Path) -> Iterator[Path]:
    """Build a directory in one piece: yield an empty temporary directory to fill, then swap it in as ``path``.

    When the block ends without an error, the files are flushed to disk and the directory replaces ``path`` (the
    old one is deleted). If another process put a complete directory there in the meantime, that one is kept and
    this one dropped: both describe the same thing, as cache entries do. On an error the temporary directory is
    deleted and ``path`` is left as it was.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temporary(path)
    tmp.mkdir()
    try:
        yield tmp
        for f in tmp.rglob("*"):
            if f.is_file():
                with f.open("rb") as handle:
                    os.fsync(handle.fileno())
        _swap_in(tmp, path)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _fsync_dir(path.parent)


def _swap_in(tmp: Path, path: Path, attempts: int = 20) -> None:
    """Move directory ``tmp`` to ``path``, replacing what is there (or keep another writer's complete copy)."""
    error: OSError | None = None
    for _ in range(attempts):
        old: Path | None = None
        if path.exists():
            old = path.with_name(f".{path.name}.{uuid.uuid4().hex}.old")
            try:
                path.replace(old)
            except FileNotFoundError:  # another writer moved it first
                old = None
        try:
            tmp.replace(path)
            return
        except OSError as exc:
            if path.is_dir():  # another writer's complete copy is in place: keep it
                shutil.rmtree(tmp, ignore_errors=True)
                return
            error = exc  # it was moved away meanwhile: try again
        finally:
            if old is not None:
                shutil.rmtree(old, ignore_errors=True)
    assert error is not None
    raise error


def remove(path: str | Path) -> None:
    """Delete a file or a directory tree, ignoring one that is already gone."""
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)
