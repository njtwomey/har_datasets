"""Package settings, read from the environment and an optional ``.env`` file.

All variables use the ``HAR_`` prefix, e.g. in ``.env``::

    HAR_DATA_HOME=/big/disk/har
    HAR_LOG_LEVEL=DEBUG
"""

from __future__ import annotations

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the (cached) settings. Call ``get_settings.cache_clear()`` after changing the environment."""
    return Settings()


#: name of the default data home, looked for in the working directory and its parents
DEFAULT_HOME = ".data_caches"


def data_home(home: str | Path | None = None) -> Path:
    """Root directory for data: the explicit argument, else ``HAR_DATA_HOME``, else ``.data_caches``.

    Without an explicit setting, the first existing ``.data_caches`` in the working directory or one of its
    parents is used (so code run from a sub-folder, such as a notebook, finds the project's data), else
    ``./.data_caches``.
    """
    if home is not None:
        return Path(home).expanduser()
    settings = get_settings()
    if "data_home" in settings.model_fields_set:
        return settings.data_home.expanduser()
    here = Path(DEFAULT_HOME)
    if here.is_dir():
        return here
    for parent in Path.cwd().resolve().parents:
        if (parent / DEFAULT_HOME).is_dir():
            return parent / DEFAULT_HOME
    return here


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
