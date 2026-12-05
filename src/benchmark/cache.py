"""Windows for a registered dataset and flow, via the content-addressed cache of :mod:`har_datasets.core.cache`."""

from __future__ import annotations

from har_datasets.core.cache import Cache
from har_datasets.core.windows import Windows
from har_datasets.datasets.registry import load
from har_datasets.flows import Flow


def cached_windows(dataset: str, flow: Flow, cache: Cache | None = None) -> Windows:
    """Return ``flow(load(dataset))``, reusing any cached prefix of the flow.

    Args:
        dataset: Registered dataset name.
        flow: Preprocessing flow.
        cache: Cache to use; a default on-disk cache when None.

    Returns:
        The (fingerprinted) windows.
    """
    return flow(load(dataset), cache=cache if cache is not None else Cache())
