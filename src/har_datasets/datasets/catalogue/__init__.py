"""The dataset catalogue: one module per dataset, each defining and registering a :class:`DatasetBuilder`.

Importing this package registers every dataset. To add one, write a module here (see any existing one, or
``src/demo/custom_dataset.py`` for a dataset defined outside the package) and import it below.
"""

from har_datasets.datasets.catalogue import (  # noqa: F401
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
