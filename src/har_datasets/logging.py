"""Logging via loguru.

Following loguru's convention for libraries, messages from ``har_datasets`` are disabled until an
application opts in::

    import har_datasets as hd

    hd.enable_logging("INFO")  # or "DEBUG" for per-step detail
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from loguru import logger

__all__ = ["disable_logging", "enable_logging", "logger", "timed"]

_handler_ids: list[int] = []


def enable_logging(level: str | None = None, log_file: str | Path | None = None) -> None:
    """Show ``har_datasets`` log messages on stderr (and optionally a file).

    Args:
        level: Minimum level, e.g. ``"DEBUG"``; defaults to ``HAR_LOG_LEVEL``.
        log_file: Also write messages here; defaults to ``HAR_LOG_FILE``.
    """
    from har_datasets.core.config import get_settings

    settings = get_settings()
    level = level or settings.log_level
    log_file = log_file or settings.log_file
    logger.enable("har_datasets")
    _remove_handlers()
    with suppress(ValueError):  # loguru's default stderr handler logs everything at DEBUG; replace it with ours
        logger.remove(0)
    fmt = "<green>{time:HH:mm:ss}</green> <level>{level: <7}</level> <cyan>{name}</cyan> {message}"
    _handler_ids.append(logger.add(sys.stderr, level=level, format=fmt, filter="har_datasets"))
    if log_file:
        _handler_ids.append(logger.add(log_file, level="DEBUG", filter="har_datasets", enqueue=True))


def disable_logging() -> None:
    """Silence ``har_datasets`` log messages again and remove the handlers added by :func:`enable_logging`."""
    logger.disable("har_datasets")
    _remove_handlers()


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
