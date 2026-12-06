"""Datasets: the loader machinery plus the catalogue of built-in datasets.

* :mod:`~har_datasets.datasets.base`: the :class:`DatasetBuilder` contract every dataset implements
* :mod:`~har_datasets.datasets.registry`: ``register`` / ``load`` / ``list_datasets`` / ``get_builder``
* :mod:`~har_datasets.datasets.archives`: archive extraction helpers
* :mod:`~har_datasets.datasets.catalogue`: one module per dataset (importing it registers them all)

The catalogue modules are re-exported here, so ``from har_datasets.datasets import pamap2`` works.
"""

from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue import (
    daphnet_fog,
    dsads,
    gotov,
    hang_time_har,
    har70plus,
    harth,
    hhar,
    ku_har,
    mex,
    mhealth,
    ntnu_har_children,
    opportunity,
    pamap2,
    realdisp,
    sphere_challenge,
    uci_har,
    usc_had,
    vtt_coniot,
    wisdm19,
)
from har_datasets.datasets.registry import get_builder, get_info, list_datasets, load, register

__all__ = [
    "DatasetBuilder",
    "RawSession",
    "daphnet_fog",
    "dsads",
    "get_builder",
    "get_info",
    "gotov",
    "hang_time_har",
    "har70plus",
    "harth",
    "hhar",
    "ku_har",
    "list_datasets",
    "load",
    "mex",
    "mhealth",
    "ntnu_har_children",
    "opportunity",
    "pamap2",
    "realdisp",
    "register",
    "sphere_challenge",
    "uci_har",
    "usc_had",
    "vtt_coniot",
    "wisdm19",
]
