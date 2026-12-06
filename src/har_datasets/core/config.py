"""Package settings, read from the environment and an optional ``.env`` file.

All variables use the ``HAR_`` prefix, e.g. in ``.env``::

    HAR_DATA_HOME=/big/disk/har
    HAR_LOG_LEVEL=DEBUG

The ``.env`` file is looked for in the working directory and its parents up to the project root (the first directory
with a ``pyproject.toml`` or ``.git``), so code run from a sub-folder, such as a notebook, reads the project's
settings. A relative ``HAR_DATA_HOME`` in it is relative to the file's directory.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Global configuration.

    Attributes:
        data_home: Root for everything the package writes::

                <data_home>/
                ├── catalogue/raw/<name>/        downloads, as published
                ├── catalogue/processed/<name>/  converted datasets
                ├── cache/                       content-addressed flow / feature cache
                └── results/                     evaluations (benchmark suites, examples, your own runs)

        log_level: Default level used by :func:`har_datasets.enable_logging` and the command-line tools.
        log_file: Optional file that log messages are also written to.
    """

    model_config = SettingsConfigDict(env_prefix="HAR_", env_file=".env", env_file_encoding="utf-8", extra="ignore")

    data_home: Path = Field(Path(".data_caches"), description="Root for datasets, caches and results (see data_home())")
    log_level: LogLevel = Field("INFO", description="Default log level")
    log_file: Path | None = Field(None, description="Optional log file")


#: files that mark a project's root directory: the search for ``.env`` and ``.data_caches`` stops there
PROJECT_MARKERS = ("pyproject.toml", ".git")
#: name of the settings file, looked for in the working directory and its parents (up to the project root)
ENV_FILE = ".env"


def _search_path() -> list[Path]:
    """The working directory, then its parents up to and including the project root (only itself if there is none)."""
    cwd = Path.cwd().resolve()
    chain = [cwd, *cwd.parents]
    for i, d in enumerate(chain):
        if any((d / m).exists() for m in PROJECT_MARKERS):
            return chain[: i + 1]
    return [cwd]


def find_env_file() -> Path | None:
    """The ``.env`` file the settings are read from: the nearest one up to the project root, or None."""
    return next((d / ENV_FILE for d in _search_path() if (d / ENV_FILE).is_file()), None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the (cached) settings. Call ``get_settings.cache_clear()`` after changing the environment."""
    env_file = find_env_file()
    settings = Settings(_env_file=env_file)
    home = settings.data_home.expanduser()
    if "data_home" in settings.model_fields_set and not home.is_absolute():
        # relative to the .env file that set it, or to the working directory for an environment variable
        base = env_file.parent if env_file is not None and "HAR_DATA_HOME" not in os.environ else Path.cwd()
        settings = settings.model_copy(update={"data_home": base / home})
    return settings


#: name of the default data home, looked for in the working directory and its parents (up to the project root)
DEFAULT_HOME = ".data_caches"


def data_home(home: str | Path | None = None) -> Path:
    """Root directory for data, as an absolute path: the argument, else ``HAR_DATA_HOME``, else ``.data_caches``.

    Without an explicit setting, the first existing ``.data_caches`` in the working directory or one of its
    parents up to the project root is used (so code run from a sub-folder, such as a notebook, finds the project's
    data, but data outside the project is never picked up), else ``./.data_caches``.
    """
    if home is not None:
        return Path(home).expanduser().absolute()
    settings = get_settings()
    if "data_home" in settings.model_fields_set:
        return settings.data_home.expanduser().absolute()
    for d in _search_path():
        if (d / DEFAULT_HOME).is_dir():
            return d / DEFAULT_HOME
    return Path.cwd().resolve() / DEFAULT_HOME


def catalogue_dir(home: str | Path | None = None) -> Path:
    """Directory holding every dataset (``raw/`` downloads and ``processed/`` versions)."""
    return data_home(home) / "catalogue"


def raw_dir(name: str, home: str | Path | None = None) -> Path:
    """Directory holding the raw downloads of dataset ``name``."""
    return catalogue_dir(home) / "raw" / name


def processed_dir(name: str, home: str | Path | None = None) -> Path:
    """Directory holding the processed versions of dataset ``name``."""
    return catalogue_dir(home) / "processed" / name


def cache_dir(home: str | Path | None = None) -> Path:
    """Directory for memoised intermediate results (e.g. windowed flows)."""
    return data_home(home) / "cache"


def results_dir(*parts: str, home: str | Path | None = None) -> Path:
    """Directory for evaluation results, e.g. ``results_dir("benchmark", "basic")``."""
    return data_home(home).joinpath("results", *parts)
