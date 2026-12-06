"""Core data model: vocabularies, metadata, datasets, windows, fingerprints and the provenance cache.

Names load on first use (see :mod:`~har_datasets.core.lazy`), so importing one module of the core (say
:mod:`~har_datasets.core.fingerprint` or :mod:`~har_datasets.core.vocabulary`) does not import the rest.
"""

from typing import TYPE_CHECKING

from har_datasets.core.lazy import export_names, load_export

if TYPE_CHECKING:
    from har_datasets.core.cache import Cache
    from har_datasets.core.component import Component
    from har_datasets.core.config import data_home, results_dir
    from har_datasets.core.dataset import ACTIVITY, UNLABELLED, HARDataset, Session, concat
    from har_datasets.core.fingerprint import derive
    from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
    from har_datasets.core.vocabulary import register_modality, register_site
    from har_datasets.core.windows import Track, View, Windows, concat_windows

#: exported name -> the module that defines it
_EXPORTS = {
    "ACTIVITY": "har_datasets.core.dataset",
    "UNLABELLED": "har_datasets.core.dataset",
    "Cache": "har_datasets.core.cache",
    "ChannelSpec": "har_datasets.core.info",
    "Component": "har_datasets.core.component",
    "DatasetInfo": "har_datasets.core.info",
    "HARDataset": "har_datasets.core.dataset",
    "RemoteFile": "har_datasets.core.info",
    "Session": "har_datasets.core.dataset",
    "Track": "har_datasets.core.windows",
    "View": "har_datasets.core.windows",
    "Windows": "har_datasets.core.windows",
    "concat": "har_datasets.core.dataset",
    "concat_windows": "har_datasets.core.windows",
    "data_home": "har_datasets.core.config",
    "derive": "har_datasets.core.fingerprint",
    "imu": "har_datasets.core.info",
    "register_modality": "har_datasets.core.vocabulary",
    "register_site": "har_datasets.core.vocabulary",
    "results_dir": "har_datasets.core.config",
}


def __getattr__(name: str) -> object:
    """Import an exported name on first use."""
    return load_export(__name__, name, _EXPORTS)


def __dir__() -> list[str]:
    """Every export, loaded or not."""
    return export_names(__name__, _EXPORTS)


__all__ = [
    "ACTIVITY",
    "UNLABELLED",
    "Cache",
    "ChannelSpec",
    "Component",
    "DatasetInfo",
    "HARDataset",
    "RemoteFile",
    "Session",
    "Track",
    "View",
    "Windows",
    "concat",
    "concat_windows",
    "data_home",
    "derive",
    "imu",
    "register_modality",
    "register_site",
    "results_dir",
]
