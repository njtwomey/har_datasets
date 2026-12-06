from __future__ import annotations

import re
import subprocess
import sys
import textwrap

from loguru import logger

from har_datasets.logging import disable_logging, enable_logging


def _library_log(level: str, message: str) -> None:
    """Log as if from inside the package (loguru names a record after the caller's module)."""
    exec(f"logger.log({level!r}, {message!r})", {"__name__": "har_datasets.probe", "logger": logger})


def _run(code: str) -> str:
    """Run ``code`` in a fresh interpreter (loguru's default handler untouched) and return its stderr."""
    prelude = textwrap.dedent("""
        from loguru import logger
        import har_datasets as hd
        def library(level, message):
            exec(f"logger.log({level!r}, {message!r})", {"__name__": "har_datasets.probe", "logger": logger})
    """)
    out = subprocess.run([sys.executable, "-c", prelude + textwrap.dedent(code)], capture_output=True, text=True,
                         check=True, timeout=120)  # fmt: skip
    return re.sub(r"\x1b\[[0-9;]*m", "", out.stderr)  # loguru colours its output on CI runners


def test_application_messages_survive_enable_logging():
    err = _run("""
        logger.info("app before")
        hd.enable_logging("INFO")
        logger.info("app between")
        logger.warning("app warning")
        library("INFO", "library info")
        library("DEBUG", "library detail")
        hd.enable_logging("INFO")
        library("INFO", "library again")
        hd.disable_logging()
        logger.info("app after disable")
        library("INFO", "library silenced")
    """)
    for message in ["app before", "app between", "app warning", "app after disable"]:
        assert err.count(message) == 1, (message, err)
    assert err.count("library info") == 1  # once: not also through loguru's default handler
    assert err.count("library again") == 1  # enabling twice does not stack handlers
    assert "library detail" not in err  # below the level
    assert "library silenced" not in err


def test_also_gives_other_modules_the_same_level_and_format():
    err = _run("""
        hd.enable_logging("WARNING", also=["__main__"])
        logger.info("app info")
        logger.warning("app warning")
    """)
    assert "app info" not in err
    assert err.count("app warning") == 1
    assert "WARNING __main__ app warning" in err  # the package's format, not loguru's default


def test_application_handlers_are_left_alone():
    err = _run("""
        import sys
        logger.remove()
        logger.add(sys.stderr, format="APP {message}")
        hd.enable_logging("INFO")
        logger.info("app message")
    """)
    assert "APP app message" in err


def test_enable_and_disable(tmp_path):
    lines: list[str] = []
    sink = logger.add(lines.append, format="{message}", level="DEBUG")
    try:
        _library_log("INFO", "while disabled")
        enable_logging("INFO", log_file=tmp_path / "har.log")
        _library_log("DEBUG", "while enabled")
        disable_logging()
        _library_log("INFO", "disabled again")
    finally:
        logger.remove(sink)
    assert [line.strip() for line in lines] == ["while enabled"]
    assert "while enabled" in (tmp_path / "har.log").read_text()  # the file gets every level
