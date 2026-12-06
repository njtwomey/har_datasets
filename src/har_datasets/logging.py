"""Logging via loguru.

Following loguru's convention for libraries, messages from ``har_datasets`` are disabled until an
application opts in::

    import har_datasets as hd

    hd.enable_logging("INFO")  # or "DEBUG" for per-step detail

Turning them on never silences anyone else: your application's own loguru messages, and those of other
libraries, print exactly as before.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from loguru import Record

__all__ = ["disable_logging", "enable_logging", "logger", "timed"]

_PACKAGE = "har_datasets"
_handler_ids: list[int] = []
#: modules whose messages go to the handlers of :func:`enable_logging` (the package, plus any ``also=``)
_shown: set[str] = {_PACKAGE}
#: the handler that stands in for loguru's default one, once :func:`enable_logging` has replaced it
_default_id: int | None = None


def _ours(record: Record) -> bool:
    name = record["name"] or ""
    return any(name == m or name.startswith(f"{m}.") for m in _shown)


def _not_ours(record: Record) -> bool:
    return not _ours(record)


def enable_logging(level: str | None = None, log_file: str | Path | None = None, *, also: Iterable[str] = ()) -> None:
    """Show ``har_datasets`` log messages on stderr (and optionally a file).

    Other loguru messages are left alone: loguru's default handler keeps printing them (it only stops printing
    the package's, which would otherwise appear twice). Calling this again replaces the earlier handlers.

    Args:
        level: Minimum level, e.g. ``"DEBUG"``; defaults to ``HAR_LOG_LEVEL``.
        log_file: Also write messages here; defaults to ``HAR_LOG_FILE``.
        also: Other modules whose messages get the same level and format, e.g. ``("__main__",)`` in a script.
    """
    from har_datasets.core.config import get_settings

    settings = get_settings()
    level = level or settings.log_level
    log_file = log_file or settings.log_file
    logger.enable(_PACKAGE)
    _remove_handlers()
    _shown.clear()
    _shown.update({_PACKAGE, *also})
    _replace_default_handler()
    fmt = "<green>{time:HH:mm:ss}</green> <level>{level: <7}</level> <cyan>{name}</cyan> {message}"
    _handler_ids.append(logger.add(sys.stderr, level=level, format=fmt, filter=_ours))
    if log_file:
        _handler_ids.append(logger.add(log_file, level="DEBUG", filter=_ours, enqueue=True))


def disable_logging() -> None:
    """Silence ``har_datasets`` log messages again and remove the handlers added by :func:`enable_logging`."""
    logger.disable(_PACKAGE)
    _remove_handlers()
    _shown.clear()
    _shown.add(_PACKAGE)


def _replace_default_handler() -> None:
    """Stop loguru's default handler from printing our messages too, keeping it for everyone else's.

    Loguru starts with one handler (id 0) that prints every message to stderr. A handler's filter cannot be
    changed, so it is swapped for an identical one (same sink, level and format) that skips the modules shown by
    :func:`enable_logging`. If the application has removed the default handler, its own set-up is left alone.
    """
    global _default_id  # noqa: PLW0603
    if _default_id is not None:
        return
    try:
        logger.remove(0)
    except ValueError:
        return
    _default_id = logger.add(sys.stderr, filter=_not_ours)


def _remove_handlers() -> None:
    for hid in _handler_ids:
        with suppress(ValueError):
            logger.remove(hid)
    _handler_ids.clear()


@contextmanager
def timed(message: str, level: str = "INFO") -> Iterator[None]:
    """Log ``message`` with the elapsed wall time when the block finishes.

    Args:
        message: What is being timed.
        level: Log level of the completion message.
    """
    start = time.perf_counter()
    logger.opt(depth=2).debug("{} ...", message)
    yield
    logger.opt(depth=2).log(level, "{} done in {:.2f}s", message, time.perf_counter() - start)
