"""Name -> builder registry and the top-level ``load`` function."""

from __future__ import annotations

from pathlib import Path

from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import DatasetInfo
from har_datasets.datasets.base import DatasetBuilder

_REGISTRY: dict[str, type[DatasetBuilder]] = {}


def register(cls: type[DatasetBuilder]) -> type[DatasetBuilder]:
    """Class decorator adding a builder to the registry under ``cls.info.name``."""
    name = cls.info.name
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"Dataset {name!r} is already registered")
    _REGISTRY[name] = cls
    return cls


def _ensure_loaded() -> None:
    """Import the built-in dataset modules so they register themselves."""
    import har_datasets.datasets  # noqa: F401  (registers the built-in datasets)


def list_datasets() -> list[str]:
    """Names of all registered datasets."""
    _ensure_loaded()
    return sorted(_REGISTRY)


def get_builder(name: str, home: str | Path | None = None) -> DatasetBuilder:
    """Instantiate the builder for ``name``.

    Raises:
        KeyError: If no dataset of that name is registered.
    """
    _ensure_loaded()
    try:
        return _REGISTRY[name](home=home)
    except KeyError:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(_REGISTRY)}") from None


def get_info(name: str) -> DatasetInfo:
    """Metadata of dataset ``name`` (no download needed)."""
    return get_builder(name).info


def load(name: str, *, home: str | Path | None = None, force: bool = False) -> HARDataset:
    """Load a dataset by name, downloading and converting it on first use."""
    return get_builder(name, home=home).prepare(force=force)
